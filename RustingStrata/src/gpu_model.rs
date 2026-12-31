//! GPU decode forward for the architectures in `config::arch`. Routed experts resident in the expert cache run on the GPU; the
//! rest run on the CPU (`cpu_moe`) while the GPU computes hits and the shared expert. Mirrors `model.rs`.

use crate::config::LayerKind;
use crate::cpu_worker::{CpuWorker, TMAX};

/// Slots that `step_rows` decodes in one forward (its graphs are keyed by up to this many slots); `TMAX` is the
/// wider limit of a multi-token verify.
pub const STEP_ROWS: usize = 4;
pub fn step_rows_max() -> usize {
    static N: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| std::env::var("STRATA_STEP_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(STEP_ROWS).clamp(1, TMAX - 1));
    *N
}
/// Lazily grown scratch that does not depend on the model's shapes: the CUDA gemmd slot (16 MiB) and split-K slot (16 MiB).
const LAZY_FIXED: usize = 32 << 20;

static AUTO_RESERVE_EXACT: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("STRATA_AUTO_RESERVE_EXACT").is_none_or(|v| v != "0"));

/// VRAM the expert slots leave beyond `--vram-margin` for scratch the backend allocates lazily after them: the fixed
/// slots plus the int8 activation buffer of `q8_x`, which holds `rows x cols x 11/8` bytes for the widest GEMM input
/// (the hyper-connection read of Qwen4-35B-A3B takes its `hc_n * n_embd` = 8192 columns: 44 MiB at a 4096-token chunk),
/// and the MoE gate's copy of the routed experts' input, `n_embd` columns.
fn lazy_scratch(c: &crate::config::ModelConfig, chunk_rows: usize) -> usize {
    let cols = [c.n_embd, c.hc_n * c.n_embd, c.n_head * c.head_dim, c.n_ff, c.n_ff_exp, c.n_ff_shexp, c.ssm_d_inner].into_iter().max().unwrap_or(0);
    LAZY_FIXED + (chunk_rows * cols * 11).div_ceil(8) + (chunk_rows * c.n_embd * 11).div_ceil(8)
}

fn attn_part_bytes(n_head: usize, head_dim: usize, rows: usize) -> usize {
    rows.saturating_mul(n_head).saturating_mul(ATT_SPLITS).saturating_mul(head_dim + 2).saturating_mul(4)
}

/// VRAM the pool allocation and its fill hold beyond the pool buffers' own bytes: per-pool
/// allocator segment rounding plus the fill's retained staging (measured 384-467 MiB at a
/// 4724 MiB pool on the RTX 4070 SUPER: free fell 5352 -> 244 MiB where the budget left
/// 628). Charged in the fit reserve under an enforced margin; the post-fit trim in
/// `load_part` re-measures and covers any excess over this allowance.
const POOL_FILL_OVERHEAD: usize = 512 << 20;

fn post_fit_reserve(lazy: usize, kv_peak: usize, pf_lazy: usize, slack: usize, overhead: usize) -> usize {
    lazy.saturating_add(kv_peak)
        .saturating_add(pf_lazy)
        .saturating_add(slack)
        .saturating_add(overhead)
        .next_multiple_of(1 << 21)
}

/// Positions a slot's attention KV starts with when it grows on demand (`GpuModel::kv_need`).
const KV_START: usize = 512;
/// The start when the slots do not all fit at `KV_START`.
const KV_MIN: usize = 256;
/// Growth attempts at smaller sizes after a slot's K/V found no VRAM for the size it wanted (`GpuModel::kv_reserve`):
/// each halves the step from the cap it has. A prompt reserves its whole length at once, so without these a failure
/// at the reserve leaves the slot at `KV_START`, too small for a window.
const KV_LADDER: usize = 4;
/// A sliding K/V window drops rows in multiples of this, so a row has the alignment of its position to every period
/// the kernels index by: the QSA ring (32) and PLE ring (16), and the QSA mask words of 128 positions, which the
/// prefill attention reads per 32-key group (with 16-key tiles, HIP at head_dim 256, a tile at an odd 16 reads the
/// bits of the next 4 blocks; a drop of 32 moved where that lands and changed the output).
const KV_DROP_STEP: usize = 128;

/// The old buffers stay live until every replacement has been allocated.
fn kv_replacement_bytes(bytes: usize, cap: usize, new: usize) -> usize {
    bytes / cap * new
}

/// Aim to leave the full placement margin and 64 MiB slack after allocating the replacements.
fn kv_growth_shrink(need: usize, free: usize, vram_margin: usize) -> usize {
    need.saturating_add(vram_margin).saturating_sub(free).saturating_add(64 << 20)
}

const PROMPT_CACHE_VRAM_SLACK: usize = 64 << 20;

fn prompt_cache_headroom(margin: usize, free: usize, cost: usize) -> (usize, usize) {
    let target = margin.saturating_add(cost).saturating_add(PROMPT_CACHE_VRAM_SLACK);
    (target, target.saturating_sub(free))
}
use crate::backend::{att_gqa_min, ATT_SPLITS, Backend, Buf, GpuTensor};
use crate::expert_cache::ExpertCache;
use crate::model::Model;
use crate::ops::Sampler;
use crate::quant::GgmlType;
use anyhow::{bail, ensure, Context};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::time::Duration;

/// Hits and misses of one layer's routing read from the mailbox (a slot < 0 is an expert on the CPU). R1 prints
/// their sum per run; `record` and the hit rate use the same numbers.
/// Expert placement checkpoint stride: short generations adapt every 4 tokens (when the configured stride is 8 or
/// less) so a freshly learned routing change can take effect before the reply ends; longer runs keep `base`.
fn adapt_interval(base: usize, count: usize) -> usize {
    if base == 0 { 0 } else if count < 64 && base <= 8 { base.min(4) } else { base }
}

fn tally(routing: &[(i32, f32, i32)]) -> (usize, usize) {
    let misses = routing.iter().filter(|x| x.2 < 0).count();
    (routing.len() - misses, misses)
}

/// The decode attention `gq_min` for `nt` tokens from position `pos`. The kernels pick the regime per token; when all
/// tokens fall on one side of ATT_GQA_MIN, i32::MAX (one head per block) or 0 (GQA) gives the same result and lets the
/// backend launch only the kernel that works.
/// Serializes tests that mutate process env (STRATA_EXPERT_MB) or load models whose
/// sizing reads it, against parallel tests loading models concurrently (Pass 55).
#[cfg(test)]
pub(crate) static PREFILL_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn gq_min(pos: usize, nt: usize) -> i32 {
    let m = att_gqa_min();
    if pos + nt < m as usize { i32::MAX } else if pos + 1 >= m as usize { 0 } else { m }
}

/// The `gq_min` of a `step_rows` forward: `i32::MAX` when every row is below `ATT_GQA_MIN`, 0 when every row
/// is from it on, else the mixed threshold (the kernels then pick per token by its step row, as the per-row
/// `gq_min(pos, 1)` loop did).
fn gq_min_rows(rows: &[(usize, usize)]) -> i32 {
    let m = att_gqa_min() as i64;
    if rows.iter().all(|&(_, p)| p as i64 + 1 < m) { i32::MAX }
    else if rows.iter().all(|&(_, p)| p as i64 + 1 >= m) { 0 }
    else { m as i32 }
}

/// Grouped exact attention kill-switch (default ON): `STRATA_GROUPED_ATTN=0` restores the per-row
/// `attn_decode_q` loops (prefill `exact_attn` in `prefill.rs`, the `step_rows` branch in `layer`) for
/// bisection. Grouping batches tokens across launches only; each token keeps its single-token kernel,
/// split count and merge reduction, so no logit bit moves.
static GROUPED_ATTN: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("STRATA_GROUPED_ATTN").is_none_or(|v| v != "0"));

/// A growth of a slot's K/V that found no VRAM and left the slot as it was (`GpuModel::kv_resize`): the caller may
/// keep a sliding window of the rows the slot has instead (`GpuModel::kv_reserve`).
#[derive(Debug)]
struct KvNoRoom(String);
impl std::fmt::Display for KvNoRoom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(&self.0) }
}
impl std::error::Error for KvNoRoom {}

/// Tests: a growth of a slot's K/V past this many positions finds no VRAM (`GpuModel::kv_resize`).
#[cfg(test)]
static KV_FAIL_ABOVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);

/// Set once the ext-draft re-anchor meets an unsupported shape (`GpuModel::ext_draft_reanchor`): the rest of the
/// run keeps the legacy pend catch-up instead of the KV copy.
static REANCHOR_DEAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

thread_local! {
    /// Specter-lite prefetch accumulator (`STRATA_PREFETCH`, DEFAULT ON wave 8; `=0` kills it): the external
    /// draft's per-layer expert counts for the current draft phase, harvested into the target cache's heat by
    /// `ext_draft_spec_step` before the verify. Empty = off. Decode is single-threaded, so a thread-local
    /// needs no plumbing through `GpuModel`.
    static PF_COUNTS: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Wave-8 Specter activity counters: draft-phase harvests performed, and expert picks injected into the
/// target cache's heat (`cache.record` ids) across those harvests. Zero harvests on a spec run proves the
/// injection path is dormant (the pre-wave-8 fast-path bug, see `after_experts`).
static PF_HARVESTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PF_INJECTED_PICKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// (Specter harvests, injected picks) for the summary; central wires.
pub fn specter_stats() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (PF_HARVESTS.load(Relaxed), PF_INJECTED_PICKS.load(Relaxed))
}

/// The narrower of two attention windows (0: none).
fn win_min(a: usize, b: usize) -> usize { if a == 0 || b == 0 { a.max(b) } else { a.min(b) } }

/// Largest draft length the enabled N-gram types can produce: suffix/simple/map use `draft_max`, `ngram-mod`
/// uses its independent `mod_n_max`, and `ngram-cache` uses `cache_n_draft`. An empty type list keeps `draft_max`.
fn ngram_draft_cap(cfg: &crate::ngram::NgramConfig) -> usize {
    use crate::ngram::SpecType;
    if cfg.types.is_empty() { return cfg.draft_max; }
    let mut cap = 0usize;
    for ty in &cfg.types {
        let c = match ty {
            SpecType::None => 0,
            SpecType::Suffix | SpecType::NgramSimple | SpecType::NgramMapK | SpecType::NgramMapK4v => cfg.draft_max,
            SpecType::NgramMod => cfg.mod_n_max,
            SpecType::NgramCache => cfg.cache_n_draft.max(1),
        };
        cap = cap.max(c);
    }
    cap
}

/// Speculative draft cap before the context/position room: the max of `k` (MTP/DFlash fallback), the N-gram types'
/// cap and the DeltaNet snapshot cap, bounded by the backend's verify capacity (`tmax - 1`; `nsnap` also caps).
fn spec_draft_cap(k: usize, ngram: usize, has_delta: bool, nsnap: usize, tmax: usize) -> usize {
    let verify = tmax.saturating_sub(1);
    if has_delta { nsnap.min(verify) } else { k.max(ngram).min(verify) }
}

/// Whether acceptance-adaptive proposal widths are on (`STRATA_SPEC_ADAPT`, default on, mirroring
/// `STRATA_MTP_ADAPT`). The n-gram, hybrid n-gram branches and ext-draft lane size proposals through a
/// [`DraftGate`] fed by each verify's (drafted, accepted); the MTP lane keeps its own `adaptive_draft_len`.
/// Proposal widths only: accepted tokens cannot change because `verify_greedy` remains the sole arbiter.
fn spec_adapt_on() -> bool { std::env::var_os("STRATA_SPEC_ADAPT").is_none_or(|v| v != "0") }

mod arena;
mod host_share;
pub mod prefill;
pub mod pf_prof;
pub mod rpc;

use host_share::{HOST_BLOCKS, HostShare};

/// A tensor `GpuModel::load_part` never uploads: the PLE table stays on the CPU.
fn cpu_only(name: &str) -> bool { name == "per_layer_token_embd.weight" }

/// What is allocated in device memory after the expert slots and has no budget of its own: the prefetch's i32 per
/// token per expert used, `HostShare`'s hidden buffer, and the hyper-connection counts. Each takes an allocation of its
/// own, which HIP rounds to 2 MiB and Vulkan gives its own block, so the reserve adds a granule per buffer. The prefill
/// scratch is not in it (`small` covers it); the worker's mailbox is host memory on HIP and a BAR buffer on Vulkan.
fn after_pools(gpu: &dyn Backend, m: &Model) -> usize {
    let c = &m.cfg;
    let mut buffers = 0usize;
    let mut bytes = 0usize;
    if c.is_moe() && gpu.moe_prefetch_supported()
        && std::env::var("STRATA_MOE_PREFETCH").is_ok_and(|v| v != "0") {
        buffers += 1;
        bytes += 4 * (c.n_layer + 1) * c.n_expert_used;
    }
    if HostShare::will_build(m, gpu) {
        buffers += 1;
        bytes += HostShare::device_bytes(m);
    }
    if c.hc_n > 0 { buffers += 1 }
    if dense_prefetch_mib(gpu, c) > 0 {
        buffers += 1;
        bytes += 16 * DENSE_PF_MAX * c.n_layer;
    }
    (buffers << 21) + bytes
}

/// A tensor `GpuModel::load_part` converts on upload (`Backend::upload`): F16 to F32. Expert tensors (`*_exps.`) are
/// copied raw and keep their type.
fn f32_up(name: &str, ty: GgmlType) -> bool { ty == GgmlType::F16 && !name.contains("_exps.") && !name.starts_with("dflash.") }

/// The weight types a GPU load of `g` leaves for the kernels, in the order first seen: `cpu_only` tensors skipped,
/// `f32_up` tensors rewritten as `backend::upload_type` stores them, and tensors `load_part`'s gate rejects left out
/// (the load itself then fails). Used by the Vulkan shared-memory preflight; no model is loaded.
pub fn gpu_weight_types(g: &crate::gguf::Gguf) -> Vec<GgmlType> {
    let mut v: Vec<GgmlType> = vec![];
    for t in g.tensors.values() {
        if cpu_only(&t.name) { continue; }
        let Ok(ty) = GgmlType::from_u32(t.ty) else { continue };  // load_part rejects the tensor
        let ty = if f32_up(&t.name, ty) { crate::backend::upload_type(ty) } else { ty };
        if ty.gpu("vulkan") && !v.contains(&ty) { v.push(ty); }  // F16 has no kernels: load_part rejects it
    }
    v
}

/// Scratch rows for `hc_read` and `ple`: the decode buffers (`GpuModel::hc_at`) or the prefill slab, where `gemm`
/// runs their matrices as dense GEMMs over the chunk. `hq` 0: no int8 copy of h.
#[derive(Clone, Copy)]
struct HcAt { xn: u64, xnq: u64, lo: u64, hg: u64, inj: u64, h: u64, hq: u64, emb: u64, pk: u64, pq: u64, pg: u64, pn: u64, pv: u64, gemm: bool }

enum Mixer {
    Delta {
        qkv: GpuTensor, gate: GpuTensor, beta: GpuTensor, alpha: GpuTensor, dt_bias: GpuTensor, a: GpuTensor,
        /// Conv and DeltaNet states per slot (`use_slot`).
        conv_w: GpuTensor, norm: GpuTensor, out: GpuTensor, conv: Vec<Buf>, s: Vec<Buf>,
        /// Conv and DeltaNet checkpointed snapshots (`sc`, `ss`) + saved verify inputs (`y_s`, `b_s`, `g_s`) for strided rollback.
        snap: Option<(Buf, Buf, Buf, Buf, Buf)>,
    },
    /// `kc`, `vc`: the KV cache per slot.
    Attn { q: GpuTensor, k: GpuTensor, v: GpuTensor, qn: Option<GpuTensor>, kn: Option<GpuTensor>, gate: Option<GpuTensor>, o: GpuTensor, kc: Vec<Buf>, vc: Vec<Buf>, qsa: Option<Qsa>, sink: Option<GpuTensor> },
}

/// QSA indexer of an attention layer (qwen4exp, see `Model::qsa`): projections and norms, the pooled keys (128 floats
/// per block of 4 positions, one buffer per slot) and the byte offset of this layer's 32 rows in `QsaBufs::ring`.
struct Qsa { kp: GpuTensor, qp: GpuTensor, kn: GpuTensor, qn: GpuTensor, pool: Vec<Buf>, ring: u64 }

/// QSA scratch shared by the layers: raw indexer keys of each layer's last 32 positions (`QSA_RING` floats a layer)
/// and their copy at `save_state`, block scores (rows of `nbs`), cell lists (rows of `sst`: decode rows 0 .. `TMAX`,
/// prefill rows 0 .. the chunk under `STRATA_QSA_GATHER`), prefill masks (rows of `mw` words).
struct QsaBufs { ring: Vec<Buf>, saved: Vec<Buf>, score: Buf, sel: Buf, mask: Buf, top: usize, nbs: usize, sst: usize, mw: usize }

/// Positions a QSA pool block covers, the indexer head size and heads (the kernels' QSA_D and QSA_H).
const QSA_POOL: usize = 4;
const QSA_D: usize = 128;
const QSA_H: usize = 4;
const QSA_RING: usize = 32 * QSA_D;
/// Query rows per `qsa_select` launch in prefill (score rows).
const QSA_ROWS: usize = 64;
/// CUDA and HIP backends can select the QSA gather kernel from an eligible prompt position; a windowed slot or a
/// backend without a compatible gather implementation stays on the masked/tile path. HIP retains its existing
/// `STRATA_QSA_GATHER` policy and default. CUDA is experimental and opt-in through `STRATA_CUDA_QSA_GATHER`; unset
/// or zero leaves masked attention as the default. Vulkan has no gather implementation and always uses the tile path.

struct Shared { gate_inp: Option<GpuTensor>, gate: GpuTensor, up: GpuTensor, down: GpuTensor }

/// One adapter's `ffn_down_exps` factors of a layer for `lora_rows`: A (nexp x rank x n_ff_exp) and B (nexp x n_embd x
/// rank) as f32, and m = scale * alpha / rank.
struct LoraDown { mult: f32, rank: usize, nexp: usize, a: Buf, b: Buf }

enum Ffn {
    Dense { gate: GpuTensor, up: GpuTensor, down: GpuTensor },
    Moe { router: GpuTensor, shared: Option<Shared>, bias: Option<GpuTensor> },
}

/// Most tokens a fused `hc_write_norm` takes (its ticket buffer); more run the two kernels.
const HC_CNT: usize = 64;

/// qwen4exp hyper-connection read weights (`{p}norm/down/up/inject.weight`, see `Model::hc_read`).
struct HcRead { norm: GpuTensor, down: GpuTensor, up: GpuTensor, inject: Option<GpuTensor> }

/// qwen4exp PLE block weights (see `Model::ple`); `conv` as f32 [channel][tap].
struct Ple { key: GpuTensor, value: GpuTensor, norm_key: GpuTensor, norm_query: GpuTensor, norm_conv: GpuTensor, conv: GpuTensor }

/// GPU-side PLE input staging: fixed device buffers (double buffered for graph-safe replay) fed through the backend
/// offload side stream/events, allocated entirely at load before any graph capture. `slots[0]` aliases the existing
/// `"emb"` buffer so single-slot/split paths keep their historical addresses; single un-split models add a second
/// slot and key their decode graphs by parity. Prefill chunks get two fixed slots so successive chunks cannot race.
struct PleGpu {
    offload: std::sync::Arc<dyn crate::backend::PleOffload>,
    slots: Vec<Buf>,
    active: usize,
    next_slot: usize,
    pf_slots: Vec<Buf>,
    pf_active: usize,
    pf_next: usize,
    /// Page-locked host staging for the decode/verify PLE value upload (`PleOffload::copy_pinned_to_slot` hook).
    stage: Option<Box<dyn crate::backend::PinnedHost>>,
}

/// Event slot ids in `PleOffload`: decode double buffer uses 0..2, prefill chunks use 2..4.
const PLE_DECODE_SLOTS: usize = 2;
const PLE_PREFILL_EVENT_BASE: usize = 2;

/// `attn_norm` / `post_norm` for a plain residual; `hc` (attention and FFN reads) for hyper-connections.
/// Buffers of `step_batch`: positions (2 ints a row), the KV cache addresses of each row's slot (2 a row, per
/// layer) for `rows` rows; logits and argmax for `cap` rows; attention partials for `cap` rows at `ATT_SPLITS`
/// splits (more rows fit at fewer splits).
/// `dense`: every layer attention and a dense FFN (the forward of `batch_rows`); else `prefill_chunk` in rows mode.
struct Batch { dense: bool, cap: usize, rows: usize, step: Buf, kvt: Buf, logits: Buf, amax: Buf, attp: Buf }

/// SenseNova-Loop manifold-constrained hyper-connection (mHC) router (`mhc_attn` or `mhc_ffn`).
#[derive(Clone)]
struct MhcRouter { weight: GpuTensor, buf: Buf, out_dim: usize }

/// `Backend::dense_prefetch`'s ranges: `DENSE_PF_MAX` pairs (address, bytes) of `u64` per layer in `table`, `n` of them
/// in use for layer `il - first`.
struct DensePf { table: Buf, n: Vec<usize> }

const DENSE_PF_MAX: usize = 8;

/// `STRATA_DENSE_PREFETCH` in MiB (default 48, 0: off), where the backend has the kernel and the model has experts.
/// Qwen4-35B-A3B on gfx1201: 48, 64 and 96 MiB all decode 2 % faster; 48 reads the least.
const DENSE_PF_MIB: usize = 48;
fn dense_prefetch_mib(gpu: &dyn Backend, c: &crate::config::ModelConfig) -> usize {
    if !c.is_moe() || !gpu.dense_prefetch_supported() { return 0 }
    std::env::var("STRATA_DENSE_PREFETCH").ok().and_then(|v| v.parse().ok()).unwrap_or(DENSE_PF_MIB)
}

/// What the layer's attention or DeltaNet reads first, in reading order: the hyper-connection read, then the mixer's
/// projections. Each range is cut to what is left of `cap` bytes.
fn dense_ranges(l: &Layer, mut cap: usize) -> Vec<(u64, usize)> {
    let mut ts: Vec<&GpuTensor> = Vec::new();
    if let Some([r, _]) = &l.hc { ts.extend([&r.down, &r.up]); }
    match &l.mixer {
        Mixer::Delta { qkv, gate, beta, alpha, out, .. } => ts.extend([qkv, gate, beta, alpha, out]),
        Mixer::Attn { q, k, v, gate, o, .. } => { ts.extend([q, k, v]); ts.extend(gate.as_ref()); ts.push(o); }
    }
    let mut v = Vec::new();
    for t in ts.into_iter().take(DENSE_PF_MAX) {
        let n = t.bytes().min(cap) & !127;
        if n == 0 { continue }
        v.push((t.ptr, n));
        cap -= n;
    }
    v
}

struct Layer { attn_norm: Option<GpuTensor>, post_norm: Option<GpuTensor>, hc: Option<[HcRead; 2]>, mhc: Option<(u8, MhcRouter, MhcRouter)>, ple: Option<Ple>, mixer: Mixer, ffn: Ffn }

/// MTP draft head: the `nextn` block (layer n_layer) with its own KV cache and CPU worker.
/// Buffers for a copy of the DeltaNet (conv, s) states of `layers` (all or none).
/// `host`: in host memory where the backend has it (`Backend::host_buf`), as for the saved state of each of several
/// slots, which is copied only at a prompt's start and end; the VRAM goes to the slots' live state and the experts.
fn alloc_saved(g: &dyn Backend, layers: &[Layer], host: bool) -> anyhow::Result<Vec<(Buf, Buf)>> {
    let a = |n: usize| -> anyhow::Result<Buf> { match if host { g.host_buf(n)? } else { None } { Some(b) => Ok(b), None => g.alloc(n) } };
    saved_lens(layers).map(|(c, s)| Ok((a(c)?, a(s)?))).collect()
}

/// The lengths of the buffers `alloc_saved` makes: a pair for each recurrent layer.
fn saved_lens(layers: &[Layer]) -> impl Iterator<Item = (usize, usize)> + '_ {
    layers.iter().filter_map(|l| match &l.mixer { Mixer::Delta { conv, s, .. } => Some((conv[0].len(), s[0].len())), _ => None })
}

/// A saved conversation state in host memory: its tokens, the PLE tokens before it, the `slot` buffers and the KV
/// rows of its positions in each attention layer.
/// `sys`: the state right after a system prompt (`stash`). It is kept when a conversation that starts with it is parked,
/// and copied, not taken, when a prompt starts from it, so several system prompts stay reusable across conversations.
#[derive(Clone)]
struct Parked { ids: Vec<u32>, owner: u64, parts: Vec<PartCopy>, sys: bool }

/// One part's share of a parked state: its history ring position, saved slot buffers and KV rows.
#[derive(Clone)]
struct PartCopy { ple_prev: [i64; 2], slot: Vec<Vec<u8>>, kv: Vec<Vec<u8>> }

impl Parked {
    fn bytes(&self) -> usize { self.parts.iter().flat_map(|p| p.slot.iter().chain(&p.kv)).map(Vec::len).sum() }

    /// Whether two states hold the same buffers. A draft head present or set aside changes which the model has, so a
    /// state parked with one must not replace or shadow a state parked without it. Slot buffers are whole copies and
    /// their lengths compare directly; a KV copy holds one row per token of its own state, so what must match is the
    /// per-row width (the two states may hold different numbers of tokens).
    fn same_shape(&self, other: &Parked) -> bool {
        // A state with no tokens holds no rows, so a copy length says nothing about its width.
        if self.ids.is_empty() || other.ids.is_empty() { return false }
        self.parts.len() == other.parts.len()
            && self.parts.iter().zip(&other.parts).all(|(x, y)| {
                x.slot.len() == y.slot.len() && x.slot.iter().zip(&y.slot).all(|(m, n)| m.len() == n.len())
                    && x.kv.len() == y.kv.len()
                    && x.kv.iter().zip(&y.kv).all(|(m, n)| m.len() % self.ids.len() == 0
                        && n.len() % other.ids.len() == 0
                        && m.len() / self.ids.len() == n.len() / other.ids.len())
            })
    }
}

/// Standalone EAGLE3 1-layer GPU weights and scratch buffers.
struct Eagle3Gpu {
    cfg: crate::config::Eagle3Config,
    fc: GpuTensor,
    output: GpuTensor,
    /// `[TMAX, 3 * n_embd]` concatenated hidden states extracted before `extract_layers`.
    feat: Buf,
    /// `[TMAX, n_embd]` output of `fc` for the last target forward.
    cur_g: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    att: Buf,
    attp: Buf,
    ge: Buf,
    ue: Buf,
}

struct DFlashConv {
    base: GpuTensor,
    proj: GpuTensor,
}

struct DFlash2Selector {
    hidden_proj: GpuTensor,
    h_proj: Buf,
    pred_raw: Vec<u8>,
    pred_ty: GgmlType,
    succ_raw: Vec<u8>,
    succ_ty: GgmlType,
    rank: usize,
    top_k: usize,
}

struct DSparkMarkov {
    w1_ty: GgmlType,
    w1_raw: Vec<u8>,
    w2: GpuTensor,
    rank: usize,
    w1buf: Buf,
    bias: Buf,
    amax: Buf,
    /// Dequantized DSpark confidence head: `conf_proj.weight` as `[n_embd + rank]` f32 + its bias.
    /// `None` when the draft ships no confidence head. Feature per position:
    /// `[normalized draft hidden(i); markov_w1[prev(i)]]`, conf = sigmoid(w · feat + b).
    conf: Option<(Vec<f32>, f32)>,
}

impl DFlash2Selector {
    fn dequant_codebook_row(raw: &[u8], ty: GgmlType, tok: u32, rank: usize, dst: &mut [f32]) {
        let rb = ty.row_bytes(rank as u64);
        let off = tok as usize * rb;
        if off + rb <= raw.len() {
            crate::quant::dequant_row(ty, &raw[off..off + rb], dst);
        } else {
            dst.fill(0.0);
        }
    }

    fn select_path_topk(
        &self,
        anchor_tok: u32,
        k_eff: usize,
        topk: &[(u32, f32)],
        k_top: usize,
        short_ids: Option<&[u32]>,
        h_proj: &[f32],
        out_mult: f32,
        smp: &mut Sampler,
    ) -> anyhow::Result<(Vec<u32>, Vec<Vec<(usize, f32)>>)> {
        let rank = self.rank;
        let mut pred = anchor_tok;
        let mut toks = Vec::with_capacity(k_eff);
        let mut q_dists = Vec::new();
        let mut pred_buf = [0f32; 256];
        let mut succ_buf = [0f32; 256];
        let mut q_buf = [0f32; 256];
        let mut scores_buf = [0f32; 32];
        let mut pred_heap = Vec::new();
        let mut succ_heap = Vec::new();
        let mut q_heap = Vec::new();
        let mut scores_heap = Vec::new();
        let pred_vec: &mut [f32] = if rank <= pred_buf.len() { &mut pred_buf[..rank] } else { pred_heap.resize(rank, 0.0); &mut pred_heap };
        let succ_vec: &mut [f32] = if rank <= succ_buf.len() { &mut succ_buf[..rank] } else { succ_heap.resize(rank, 0.0); &mut succ_heap };
        let q_vec: &mut [f32] = if rank <= q_buf.len() { &mut q_buf[..rank] } else { q_heap.resize(rank, 0.0); &mut q_heap };
        let scores: &mut [f32] = if k_top <= scores_buf.len() { &mut scores_buf[..k_top] } else { scores_heap.resize(k_top, 0.0); &mut scores_heap };

        for pos in 0..k_eff {
            let row_cands = &topk[pos * k_top..(pos + 1) * k_top];
            Self::dequant_codebook_row(&self.pred_raw, self.pred_ty, pred, rank, pred_vec);
            let hp = &h_proj[pos * rank..(pos + 1) * rank];
            for r in 0..rank {
                q_vec[r] = pred_vec[r] * hp[r];
            }
            let mut best_i = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            for (j, &(idx_u32, u)) in row_cands.iter().enumerate() {
                let idx = idx_u32 as usize;
                let tok_id = short_ids.map_or(idx_u32, |ids| ids[idx]);
                Self::dequant_codebook_row(&self.succ_raw, self.succ_ty, tok_id, rank, succ_vec);
                let dot: f32 = q_vec.iter().zip(succ_vec.iter()).map(|(&a, &b)| a * b).sum();
                let s = u * out_mult + dot;
                scores[j] = s;
                if s > best_s {
                    best_s = s;
                    best_i = j;
                }
            }
            if smp.temp <= 0.0 {
                let chosen_idx = row_cands[best_i].0 as usize;
                pred = short_ids.map_or(chosen_idx as u32, |ids| ids[chosen_idx]);
                toks.push(pred);
            } else {
                let (loc_i, q_local) = smp.draft_dist(&scores[..row_cands.len()])?;
                let chosen_idx = row_cands[loc_i as usize].0 as usize;
                pred = short_ids.map_or(chosen_idx as u32, |ids| ids[chosen_idx]);
                toks.push(pred);
                let q_mapped = q_local
                    .into_iter()
                    .map(|(j, p)| {
                        let idx = row_cands[j].0 as usize;
                        (short_ids.map_or(idx, |ids| ids[idx] as usize), p)
                    })
                    .collect();
                q_dists.push(q_mapped);
            }
        }
        Ok((toks, q_dists))
    }

    fn select_path(
        &self,
        anchor_tok: u32,
        k_eff: usize,
        logits: &[f32],
        row_len: usize,
        short_ids: Option<&[u32]>,
        h_proj: &[f32],
        out_mult: f32,
        smp: &mut Sampler,
    ) -> anyhow::Result<(Vec<u32>, Vec<Vec<(usize, f32)>>)> {
        let k_top = self.top_k.min(row_len).max(1);
        let rank = self.rank;
        let mut pred = anchor_tok;
        let mut toks = Vec::with_capacity(k_eff);
        let mut q_dists = Vec::new();
        let mut pred_vec = vec![0f32; rank];
        let mut succ_vec = vec![0f32; rank];
        let mut q_vec = vec![0f32; rank];
        let mut row_cands: Vec<(usize, f32)> = Vec::with_capacity(row_len);
        let mut scores = vec![0f32; k_top];

        for pos in 0..k_eff {
            let row = &logits[pos * row_len..(pos + 1) * row_len];
            row_cands.clear();
            for (idx, &v) in row.iter().enumerate() {
                row_cands.push((idx, v));
            }
            if row_cands.len() > k_top {
                row_cands.select_nth_unstable_by(k_top - 1, |a, b| b.1.total_cmp(&a.1));
                row_cands.truncate(k_top);
            }
            Self::dequant_codebook_row(&self.pred_raw, self.pred_ty, pred, rank, &mut pred_vec);
            let hp = &h_proj[pos * rank..(pos + 1) * rank];
            for r in 0..rank {
                q_vec[r] = pred_vec[r] * hp[r];
            }
            let mut best_i = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            for (j, &(idx, u)) in row_cands.iter().enumerate() {
                let tok_id = short_ids.map_or(idx as u32, |ids| ids[idx]);
                Self::dequant_codebook_row(&self.succ_raw, self.succ_ty, tok_id, rank, &mut succ_vec);
                let dot: f32 = q_vec.iter().zip(&succ_vec).map(|(&a, &b)| a * b).sum();
                let s = u * out_mult + dot;
                scores[j] = s;
                if s > best_s {
                    best_s = s;
                    best_i = j;
                }
            }
            if smp.temp <= 0.0 {
                let chosen_idx = row_cands[best_i].0;
                pred = short_ids.map_or(chosen_idx as u32, |ids| ids[chosen_idx]);
                toks.push(pred);
            } else {
                let (loc_i, q_local) = smp.draft_dist(&scores[..row_cands.len()])?;
                let chosen_idx = row_cands[loc_i as usize].0;
                pred = short_ids.map_or(chosen_idx as u32, |ids| ids[chosen_idx]);
                toks.push(pred);
                let q_mapped = q_local
                    .into_iter()
                    .map(|(j, p)| {
                        let idx = row_cands[j].0;
                        (short_ids.map_or(idx, |ids| ids[idx] as usize), p)
                    })
                    .collect();
                q_dists.push(q_mapped);
            }
        }
        Ok((toks, q_dists))
    }
}

/// One Transformer block of a standalone DFlash block-diffusion draft model.
struct DFlashLayer {
    attn_norm: GpuTensor,
    q: GpuTensor,
    k: GpuTensor,
    v: GpuTensor,
    qn: GpuTensor,
    kn: GpuTensor,
    o: GpuTensor,
    post_norm: GpuTensor,
    gate: GpuTensor,
    up: GpuTensor,
    down: GpuTensor,
    attn_conv: Option<DFlashConv>,
    mlp_conv: Option<DFlashConv>,
    kc: Vec<Buf>,
    vc: Vec<Buf>,
    is_swa: bool,
}

/// Standalone DFlash parallel block-diffusion draft model GPU weights, KV cache, and scratch.
struct DFlashGpu {
    cfg: crate::config::DFlashConfig,
    fc: GpuTensor,
    hidden_norm: GpuTensor,
    norm: GpuTensor,
    layers: Vec<DFlashLayer>,
    /// `[TMAX, n_target_layers * n_embd]` concatenated post-layer target hidden states.
    feat: Buf,
    /// hc stream gate for the mean collapse (all large => plain mean), `[hc_n * n_embd]`.
    dfg: Buf,
    /// hc-mean collapse output, `[TMAX, n_embd]`.
    dfm: Buf,
    /// `[TMAX, n_embd]` projected & normalized `target_hidden = hidden_norm(fc(feat))` from the last forward.
    th: Buf,
    x: Buf,
    h: Buf,
    h2: Buf,
    conv_dyn: Buf,
    q: Buf,
    k: Buf,
    v_ctx: Buf,
    k_ctx: Buf,
    att: Buf,
    attp: Buf,
    ge: Buf,
    ue: Buf,
    ctx_step: Buf,
    step_swa: Buf,
    step_full: Buf,
    selector: Option<DFlash2Selector>,
    markov: Option<DSparkMarkov>,
    /// Number of verified target tokens already committed into `layers[*].kc/vc`.
    pos: usize,
    /// Number of verified target rows (`0..=TMAX`) in `th` waiting to be committed to `layers[*].kc/vc`.
    pend_ctx: usize,
    short: Option<Shortlist>,
    short_oob: std::cell::Cell<usize>,
    use_short: std::cell::Cell<bool>,
    cur_block: std::cell::Cell<usize>,
    low_streak: std::cell::Cell<u8>,
    /// Draft length that follows acceptance under `STRATA_DFLASH_GATE` (the #154 controller); unused otherwise.
    gate: std::cell::Cell<DraftGate>,
}

/// For an offloaded eight-token DFlash2 block, two consecutive complete misses
/// switch to one draft. Two successful probes restore the configured depth.
fn dflash_probe(block: usize, streak: u8, accepted: usize) -> (usize, u8) {
    let probing = block == 2;
    if probing != (accepted > 0) { return (block, 0); }
    if streak == 0 { return (block, 1); }
    (if probing { 8 } else { 2 }, 0)
}

struct Shortlist {
    buf: Buf,
    ids: Vec<u32>,
    in_set: Vec<bool>,
}

/// The draft file's metadata sizes the DFlash buffers and the kernels write its tensors' outputs through raw
/// addresses, so the two must agree (and fit the target's shared buffers) before anything is allocated.
pub(crate) fn dflash_check(m: &Model, dc: &crate::config::DFlashConfig, backend: &str) -> anyhow::Result<()> {
    let c = &m.cfg;
    let (ne, q, kv, hd, ff) = (dc.n_embd, dc.n_head * dc.head_dim, dc.n_head_kv * dc.head_dim, dc.head_dim, dc.n_ff);
    ensure!(dc.n_layer > 0 && ne == c.n_embd && hd > 0 && dc.n_head_kv > 0 && dc.n_head.is_multiple_of(dc.n_head_kv) && dc.n_head > 0
        && dc.n_rot <= hd && ff > 0 && (dc.mask_token_id as usize) < c.n_vocab,
        "draft model: bad DFlash metadata (layers {}, embd {ne} for a {} target, heads {}/{}x{hd}, rope {}, ff {ff}, mask token {})",
        dc.n_layer, c.n_embd, dc.n_head, dc.n_head_kv, dc.n_rot, dc.mask_token_id);
    let dim = |name: String, rows: usize, cols: usize| -> anyhow::Result<()> {
        let t = m.w.get(&name)?;
        // Auxiliary drafts bypass the target GGUF type check. F16 is expanded on upload.
        ensure!(t.ty == GgmlType::F16 || t.ty.gpu(backend),
            "draft model: {name} has type {}, which the {backend} backend does not support yet", t.ty.name());
        ensure!(t.rows == rows && t.cols == cols, "draft model: {name} is {}x{}, its metadata needs {rows}x{cols}", t.rows, t.cols);
        Ok(())
    };
    dim("dflash.fc.weight".into(), ne, dc.target_layer_ids.len() * c.n_embd)?;
    for n in ["hidden_norm", "norm"] { dim(format!("dflash.{n}.weight"), 1, ne)?; }
    let (k, g) = (dc.conv_kernel_size, dc.conv_group_size);
    ensure!(k == 0 || (g > 0 && ne.is_multiple_of(g)), "draft model: conv group size {g} does not divide {ne}");
    for il in 0..dc.n_layer {
        let l = |s: &str, rows, cols| dim(format!("dflash.blk.{il}.{s}.weight"), rows, cols);
        for (s, rows, cols) in [("attn_norm", 1, ne), ("ffn_norm", 1, ne), ("attn_q_norm", 1, hd), ("attn_k_norm", 1, hd), ("attn_q", q, ne),
            ("attn_k", kv, ne), ("attn_v", kv, ne), ("attn_output", ne, q), ("ffn_gate", ff, ne), ("ffn_up", ff, ne), ("ffn_down", ne, ff)] {
            l(s, rows, cols)?;
        }
        if k > 0 {
            for s in ["attn_conv", "mlp_conv"] {
                l(&format!("{s}_proj"), 2 * k * (ne / g), ne)?;
                let b = m.w.get(&format!("dflash.blk.{il}.{s}_base.weight"))?;  // [2, K, H], indexed flat
                ensure!(b.rows * b.cols == 2 * k * ne, "draft model: layer {il} {s}_base has {} values, its metadata needs {}", b.rows * b.cols, 2 * k * ne);
            }
        }
    }
    if dc.selector_rank > 0 { dim("dflash.selector.hidden_proj.weight".into(), dc.selector_rank, ne)?; }
    Ok(())
}

fn build_shortlist(m: &Model, gpu: &dyn Backend, output: Option<&GpuTensor>) -> anyhow::Result<Option<Shortlist>> {
    if std::env::var_os("STRATA_MTP_FULL_VOCAB").is_some() { return Ok(None); }
    let c = &m.cfg;
    if c.n_vocab <= 65536 || !gpu.supports_gemv_rows() { return Ok(None); }
    let Some(out) = output else { return Ok(None); };
    if out.ty.float_x() && !out.has_klsb() { return Ok(None); }
    let Ok(crate::gguf::Value::Arr(arr)) = m.w.g.get("tokenizer.ggml.tokens") else { return Ok(None); };
    if arr.len() != c.n_vocab { return Ok(None); }

    let mut u2b = [0xFFFFu16; 512];
    for ch in (b'!'..=b'~').chain(0xA1..=0xAC).chain(0xAE..=0xFF) {
        u2b[ch as usize] = ch as u16;
    }
    let mut next_cp = 256usize;
    for b in 0..=255u8 {
        if u2b[b as usize] == 0xFFFF { u2b[next_cp] = b as u16; next_cp += 1; }
    }
    let decode_bpe = |s: &str| -> Vec<u8> {
        let mut raw = Vec::with_capacity(s.len());
        for ch in s.chars() {
            let cu = ch as usize;
            if cu < 512 && u2b[cu] != 0xFFFF { raw.push(u2b[cu] as u8); }
            else { return s.as_bytes().to_vec(); }
        }
        raw
    };

    let mut ids = Vec::with_capacity(c.n_vocab);
    let mut in_set = vec![false; c.n_vocab];
    for (i, v) in arr.iter().enumerate() {
        let Some(s) = v.as_str() else { return Ok(None); };
        let keep = i < 4096
            || s.starts_with("<|")
            || matches!(s, "<think>" | "</think>")
            || {
                let raw = decode_bpe(s);
                match std::str::from_utf8(&raw) {
                    Ok(txt) => txt.chars().all(|ch| (ch as u32) <= 0x03FF || (0x2000..=0x2BFF).contains(&(ch as u32))),
                    Err(_) => raw.len() <= 2,
                }
            };
        if keep {
            ids.push(i as u32);
            in_set[i] = true;
        }
    }
    if ids.is_empty() || ids.len() >= c.n_vocab * 4 / 5 { return Ok(None); }
    let gpu_ids: Vec<i32> = ids.iter().map(|&x| x as i32).collect();
    let buf = gpu.zeros::<i32>(gpu_ids.len())?;
    gpu.put(&gpu_ids, &buf, 0)?;
    Ok(Some(Shortlist { buf, ids, in_set }))
}

struct MtpHead {
    layer: Layer, eh_proj: Option<GpuTensor>, enorm: GpuTensor, hnorm: GpuTensor,
    /// The head's norm, or with hyper-connections its read (`nextn.hc_head_*`). Rows of `eh` and `x` are then per
    /// stream: hc_n times as wide.
    head_norm: Option<GpuTensor>, hc_head: Option<HcRead>,
    worker: Option<CpuWorker>, step_buf: Buf, emb: Buf, eh: Buf, x: Buf, pos: usize,
    eagle: Option<Eagle3Gpu>,
    /// Row 0 of the main model's `x` (or `eagle.cur_g`) at `save_state`.
    saved_x: Buf,
    /// Accepted drafts of the last `spec_step` whose draft head entries (from the main model's hidden rows 0..) are
    /// still to be written; the next `spec_step` writes them in its first draft pass.
    pend: Vec<u32>,
    /// 12-step rolling window of draft acceptance bits (LSB = latest step), used for adaptive speculative depth.
    adapt_window: u16,
    /// Remaining plain/one-token bypass steps before probing MTP/EAGLE3 again after low acceptance.
    adapt_skip: u8,
    /// Sorted ASCII/Latin/Greek/Math/Code/Special vocab subset for fast MTP draft `lm_head` (`0.55 MB` index buffer).
    short: Option<Shortlist>,
    /// Count of out-of-shortlist tokens seen in the current sequence; >4 auto-disables shortlist cleanly.
    short_oob: std::cell::Cell<usize>,
    use_short: std::cell::Cell<bool>,
}

fn parse_mtp_adapt_thresh(s: &str) -> Option<(u32, u32)> {
    let mut it = s.split(',').filter_map(|p| p.trim().parse::<u32>().ok());
    Some((it.next()?, it.next()?))
}

fn graded_draft_len(k: usize, hits12: u32, hi: u32, mid: u32) -> usize {
    if hits12 >= hi { k } else if hits12 >= mid { k.min(2) } else { 1 }
}

/// Draft depth after the recent acceptance window. Partial-MoE runs are more sensitive because a verify pass can
/// spill experts to the CPU; fully resident runs only give up depth when acceptance has really collapsed.
/// Optional `STRATA_MTP_ADAPT_THRESH=hi,mid` (e.g. `7,5`) enables a graded curve on partially-resident MTP runs:
/// `hits12 >= hi` -> `k`, `hits12 >= mid` -> `k.min(2)`, else `1` (default `(11, 11)` matches prior behavior).
fn adaptive_draft_len(k: usize, hits12: u32, hits6: u32, partially_resident: bool, is_eagle: bool) -> usize {
    if k <= 1 { return k; }
    if partially_resident && !is_eagle {
        static THRESH: std::sync::OnceLock<(u32, u32)> = std::sync::OnceLock::new();
        let (hi, mid) = *THRESH.get_or_init(|| {
            std::env::var("STRATA_MTP_ADAPT_THRESH").ok().and_then(|s| parse_mtp_adapt_thresh(&s)).unwrap_or((11, 11))
        });
        return graded_draft_len(k, hits12, hi, mid);
    }
    let low = if partially_resident {
        hits12 < if is_eagle { 7 } else { 11 }
    } else {
        hits12 <= 2 && hits6 == 0
    };
    if low { 1 } else { k }
}

/// The acceptance gate's ceiling (`STRATA_DFLASH_GATE`): `--mtp` drafts, never more than the block can carry
/// (`block_size - 1`).
fn dflash_gate_max(k: usize, block_size: usize) -> usize {
    k.min(block_size.saturating_sub(1))
}

/// A DSpark draft length that follows acceptance (#154): one longer after a draft taken whole, one shorter after a
/// draft with nothing taken; a single rejected draft pauses drafting for `PAUSE` steps, then it tries one again.
/// Shared by the Inkling 2 DSpark path and the DFlash block path (`STRATA_DFLASH_GATE`).
/// ponytail: steps on the last verify only; weigh a moving acceptance against measured verify cost if this flaps.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct DraftGate { len: usize, pause: usize }

impl DraftGate {
    pub(crate) const PAUSE: usize = 16;

    /// Tokens to draft this step, at most `max` (0: step without a draft).
    pub(crate) fn take(&mut self, max: usize) -> usize {
        if self.pause > 0 { self.pause -= 1; return 0; }
        if self.len == 0 { self.len = max; }
        self.len.min(max)
    }

    /// `accepted` of `drafted` draft tokens were taken.
    pub(crate) fn feedback(&mut self, drafted: usize, accepted: usize, max: usize) {
        if drafted == 0 { return; }
        if accepted == drafted { self.len = (drafted + 1).min(max); }
        else if accepted == 0 && drafted == 1 { (self.len, self.pause) = (1, Self::PAUSE); }
        else if accepted == 0 { self.len = drafted - 1; }
    }
}

/// Whether a rejected speculative step should be followed by plain/one-token bypass steps. An MTP head pauses only once
/// its acceptance has collapsed, with experts partly on the CPU too: a head that drafts 3 tokens in 4 right often has 8
/// or fewer hits in a 12-step window, and pausing on that undrafted steps whose drafts paid. EAGLE3 keeps its threshold.
fn adaptive_pause_after_miss(hits12: u32, hits6: u32, partially_resident: bool, is_eagle: bool) -> bool {
    if partially_resident && is_eagle {
        hits12 <= 3 && hits6 <= 1
    } else {
        adaptive_draft_len(2, hits12, hits6, false, is_eagle) == 1
    }
}

/// What a slot keeps while another slot is current (`use_slot`): the `GpuModel` fields of the same names.
#[derive(Default)]
struct Seq { pos: usize, rope: i32, saved: Vec<(Buf, Buf)>, saved_pos: usize, saved_ids: Vec<u32>, saved_owner: u64, sys: Option<Stash>, sys_owner: u64, reply_kept: bool,
             ple_prev: [i64; 2], saved_ple_prev: [i64; 2], ple_undo: ([i64; 2], Vec<u32>) }

/// See `GpuModel::sys`.
type Stash = (Vec<Vec<u8>>, usize, [i64; 2], Vec<u32>);

/// Maximum number of intermediate DeltaNet + conv state snapshots written during a multi-token verify pass.
/// Any rollback with `keep <= SNAP_MAX` restores directly via `dtod`; `keep > SNAP_MAX` restores `snap[SNAP_MAX - 1]`
/// and replays the remaining `keep - SNAP_MAX` accepted tokens in one batch pass.
pub const SNAP_MAX: usize = 16;
pub const SNAP_STRIDE: usize = 4;

#[derive(Clone, Copy)]
struct PfAuto { min: usize, max: usize }

/// State of one native tree verification forward, read by `layer` while it runs. The metadata buffers live here
/// (cloned `Buf` handles) so they stay alive through the launch queue.
#[derive(Clone)]
struct TreeRun {
    /// Cache rows before the tree's root row (0..prefix_rows hold the committed prefix).
    prefix_rows: usize,
    /// Cache row of layout row 0 (tree rows are stored sequentially at tree_base + layout_row).
    tree_base: usize,
    /// Absolute logical position of prefix cache row 0.
    prefix_logical_start: usize,
    /// Absolute logical position of layout root row 0.
    base_logical: usize,
    row_depths: Vec<u32>,
    depths_addr: u64,
    order_addr: u64,
    masks_addr: u64,
    /// Preorder traversal of layout rows (parent before child) for branch-state conv/DeltaNet scans.
    dfs_order: Vec<usize>,
    conv_stack: Option<Buf>,
    conv_work: Option<Buf>,
    s_stack: Option<Buf>,
    s_work: Option<Buf>,
    _meta: Vec<Buf>,
}

/// Persistent scratch for GPU-native SoloSpec draft-block forwards (allocated once outside any graph capture and
/// reused across draft calls; tree verification keeps its own per-call scratch).
#[derive(Clone)]
struct DraftScratch {
    slots: usize,
    conv_bytes: usize,
    s_bytes: usize,
    depths: Buf,
    order: Buf,
    masks: Buf,
    eos: Buf,
    topk_part: Buf,
    topk_ids: Buf,
    topk_lp: Buf,
    topk_lse: Buf,
    conv_stack: Option<Buf>,
    conv_work: Option<Buf>,
    s_stack: Option<Buf>,
    s_work: Option<Buf>,
}

/// One uploaded SoloSpec draft-lane LoRA factor (`A`: rank x in_dim, `B`: out_dim x rank, FP32 device buffers).
#[derive(Clone)]
pub(crate) struct DraftLoraDevFactor {
    pub layer: usize,
    pub module: String,
    pub rank: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub scale: f32,
    pub a: Buf,
    pub b: Buf,
}

/// GPU-resident SoloSpec draft-lane LoRA adapter. Uploaded once from the bound [`crate::solospec::DraftLora`] and
/// read only by the draft forward (`GpuModel::solospec_draft_forward_gpu`); the verifier never sees these buffers.
#[derive(Clone)]
pub struct DraftLoraGpu {
    pub(crate) factors: Vec<DraftLoraDevFactor>,
}

/// Result of one GPU/CPU tree verification step (native tree forward or exact per-path fallback).
#[derive(Clone, Debug)]
pub struct TreeVerifyOutput {
    /// Number of layout rows verified (`layout.len()`).
    pub rows: usize,
    /// Vocabulary width of each logits row.
    pub n_vocab: usize,
    /// Per-row target logits, row-major `[rows * n_vocab]`.
    pub logits: Vec<f32>,
    /// Per-row greedy argmax token (first on ties).
    pub argmax: Vec<u32>,
    /// Effective target distributions used for acceptance: one-hot `(argmax, 1.0)` for greedy verification, or the
    /// sampler's truncated temperature distribution for sampled target-sampling-match verification.
    pub target_distributions: Vec<Vec<(u32, f32)>>,
    /// Accepted draft tokens along the committed path (root row excluded).
    pub accepted_tokens: Vec<u32>,
    /// Layout rows on the committed path including the root row (length == committed_count).
    pub committed_rows: Vec<usize>,
    /// Tokens of the committed path including the root token (length == committed_count).
    pub committed_tokens: Vec<u32>,
    /// EOS-agnostic bonus / next token emitted at the stopping row (not yet committed to the KV/state).
    pub next_token: u32,
    /// Probability of `next_token` under the target distribution at the stopping row (greedy: 1.0).
    pub next_token_prob: f32,
    /// Number of rows committed (root + accepted drafts).
    pub committed_count: usize,
    /// True when the native CUDA tree forward kernels ran; false for the exact per-path fallback.
    pub native_tree_forward: bool,
}

/// Backend tree capacity exposed to callers (CUDA: `STRATA_TREE_ROWS`, default 33, clamped 2..=64; other backends 0).
/// This does not change the chain verify capacity [`GpuModel::tmax`].

pub struct GpuModel<'a> {
    m: &'a Model<'a>,
    /// `STRATA_KV_HOST` prefill: VRAM copies of one host layer's K and V cache (see `load_part`).
    kv_stage: Option<(Buf, Buf)>,
    pub gpu: Box<dyn Backend>,
    layers: Vec<Layer>,
    output_norm: Option<GpuTensor>,
    /// Hyper-connection read before the head (qwen4exp, in place of output_norm).
    output_hc: Option<HcRead>,
    /// None on all but the last part of a split model.
    output: Option<GpuTensor>,
    /// qwen4exp PLE: the normalized rows of the last 16 positions (see `ple_conv`), its copy at `save_state`, the two
    /// previous tokens for the n-gram hash and their copy. The rings are per slot (`cur` indexes them).
    ple_ring: Option<Vec<(Buf, Buf)>>,
    /// qwen4exp PLE GPU input staging (fixed/double buffers + side-stream copy/events); None on backends without the
    /// offload hook (HIP/Vulkan), where the existing synchronous upload path is kept.
    ple_gpu: Option<PleGpu>,
    qsa: Option<QsaBufs>,
    ple_prev: [i64; 2],
    saved_ple_prev: [i64; 2],
    /// `ple_prev` before the last forward and that forward's tokens, for `rollback`.
    ple_undo: ([i64; 2], Vec<u32>),
    /// Scratch activations by name.
    bufs: HashMap<&'static str, Buf>,
    /// Row capacity of the main-model row buffers (max of `TMAX` and the backend's tree verify capacity).
    row_cap: usize,
    /// Active native tree verification forward metadata (None outside `tree_forward`).
    tree_run: std::cell::RefCell<Option<TreeRun>>,
    /// Active SoloSpec draft-lane LoRA factors during `solospec_draft_forward_gpu` (cloned Arc per layer).
    draft_lora_run: std::cell::RefCell<Option<std::sync::Arc<DraftLoraGpu>>>,
    /// Persistent scratch for GPU-native SoloSpec draft-block forwards (None until first use).
    draft_scratch: Option<DraftScratch>,
    /// Test hook: force the exact per-path fallback even when the native tree forward is supported.
    tree_force_fallback: std::cell::Cell<bool>,
    /// Step-prefill in progress (wave 3): routing records into the prompt
    /// accumulator for settle instead of decode counts, and adapt swaps pause.
    prompt_recording: std::cell::Cell<bool>,
    /// Test hook: run the SoloSpec draft forward uncaptured (parity check against CUDA graph replay).
    draft_force_uncaptured: std::cell::Cell<bool>,
    x: Buf,
    worker: Option<CpuWorker>,
    logits: Buf,
    /// Argmax of each logits row (greedy MTP: no full logits copy).
    amax: Buf,
    ids: Buf,
    slots: Buf,
    /// [position, CPU worker seq] for the current token, read by kernels so the graph can replay. Holds 4 * TMAX
    /// i32: the first half are step pairs, the second half is `rope_buf` (same allocation, so both upload in one copy).
    step_buf: Buf,
    /// [RoPE position, seq] for the current token when the RoPE position differs from the KV row (image prompts).
    rope_buf: Buf,
    /// Reused host staging for `put_embed` and batched step/RoPE position uploads (no per-token Vec churn).
    host_emb: Vec<f32>,
    host_step: Vec<i32>,
    /// RoPE position minus KV row for the next token (0 for text-only).
    pub rope_offset: i32,
    /// Set during an image token's `step_embed`: its M-RoPE positions [t, y, x, z] are in `mrope_buf`.
    mrope: bool,
    mrope_buf: Buf,
    /// Set while `prefill_chunk` runs image rows: segments (first row, rows, whether section s moves by one a row,
    /// else stays) and each segment's first M-RoPE positions as four [position, 0] pairs, put in `pf_mrope_buf`.
    pf_mrope: Option<(Vec<(usize, usize, [bool; 4])>, Vec<i32>)>,
    pf_mrope_buf: Option<Buf>,
    /// DeltaNet (conv, s) copies per recurrent layer and the position, for `restore_state`.
    saved: Vec<(Buf, Buf)>,
    saved_pos: usize,
    /// The tokens behind the saved state when `prefill_cached` saved it (else empty).
    saved_ids: Vec<u32>,
    /// The prompt of the last `prefill_cached`, which `keep_reply` extends with the reply (empty after another prefill).
    reply_base: Vec<u32>,
    /// Position of the state `mark_reply` saved inside the reply (0: none), which `keep_reply` takes when the reply's
    /// trailing whitespace starts there.
    reply_mark: usize,
    /// The saved state is a reply `keep_reply` kept on top of the stash (the history before it). Swapped per slot.
    reply_kept: bool,
    /// Host copy of the saved state at the end of the system prompt (`stash`): buffers, position, PLE tokens, the
    /// tokens behind it. A request whose history no longer extends the saved one (a rewritten or compacted
    /// conversation) restarts from it.
    sys: Option<Stash>,
    /// Saved states that a request with another history replaced, most recent first (`park`).
    parked: Vec<Parked>,
    /// Whose request `prefill_cached` serves (an API key's number): it reuses only states of the same owner, so one
    /// key cannot learn from the cached-token count or the response time what another key sent.
    pub owner: u64,
    /// The owners of the saved and the stashed state.
    saved_owner: u64,
    sys_owner: u64,
    /// Host memory for `parked`, in bytes (0 = keep none).
    pub cache_ram: usize,
    /// Optional disk path for persisting `parked` / `saved` conversation states across restarts (Warm Start).
    pub prompt_cache_path: Option<std::path::PathBuf>,
    pub prompt_cache_identity: u64,
    prompt_cache_vram_reserved: bool,
    ctx: usize,
    pub pos: usize,
    pub cache: Option<ExpertCache>,
    /// Swap experts every this many tokens (0 = fixed placement).
    pub adapt_every: usize,
    /// Experts one `adapt` may swap per pool (default 64; `STRATA_ADAPT_SWAPS`).
    pub adapt_swaps: usize,
    /// Serve policy: a prefill may move only a few experts and leaves decode's routing counts as they were, so each
    /// turn starts with the last reply's hot set (`ExpertCache::settle`; `STRATA_RESET_COUNTS`; `serve` turns it on).
    pub keep_decode_set: bool,
    pub hits: usize,
    pub misses: usize,
    /// Forwards this part ran (decode tokens): the base of the per-token stats `Runner::finish` prints.
    pub tokens: usize,
    /// Worker-slack proxy (Pass 66, item 3): missed layers of the previous token the CPU worker had already
    /// answered before this token's request was raised (`hit_ready` = fetched-ready-before-needed) vs those still
    /// pending (`hit_late` = the next combine will wait). Token-granularity proxy: the combine's own wait is
    /// in-kernel and not observable host-side without touching the exactness path.
    pub hit_ready: usize,
    pub hit_late: usize,
    /// Routed picks the zero-copy bus path served (mailbox slot -2: the GPU computed them from pinned host memory,
    /// bitwise-identical to the CPU worker). Pass 66 items 3/5 observability for `STRATA_BUS_SHARE`.
    pub bus_picks: usize,
    /// Greedy tokens taken by device argmax (`verify_greedy`/`step_greedy`, no full-vocab dtoh) vs by host
    /// argmax over a full logits readback (decode audit item 5; `STRATA_GREEDY_HOST=1` forces the host path).
    pub argmax_device: usize,
    pub argmax_host: usize,
    /// `after_experts` routing reads served from the worker-thread RAM double buffer vs the synchronous
    /// mailbox read (decode audit item 5; `STRATA_ROUTE_ASYNC=0` forces all misses).
    pub route_snap_hits: usize,
    pub route_snap_misses: usize,
    /// Per-layer miss counts of the previous token (indexed `il - first`), for `begin_seq`'s worker-slack check.
    last_misses: Vec<usize>,
    /// `moe_route` calls that wrote the mailbox (a GPU mailbox write) and `routing()` calls that read it back.
    pub mailbox_writes: std::cell::Cell<usize>,
    pub mailbox_reads: std::cell::Cell<usize>,
    /// Last token's routing ids of each layer, the next token's prefetch prediction (`STRATA_MOE_PREFETCH=1`).
    pids: Option<Buf>,
    /// `STRATA_DENSE_PREFETCH`: the dense weights of each layer to read while the combine waits for the CPU worker.
    dense_pf: Option<DensePf>,
    /// The GPU's share of the missed experts, read from pinned host memory (see `HostShare`).
    host_exp: Option<HostShare>,
    /// `forward` lets a layer leave its last hyper-connection stream write (of "mo") to the next layer's first
    /// hc_read, which runs it fused with its norm (`hc_write_norm`): `hc_pend` holds that buffer's address, 0 none.
    hc_defer: std::cell::Cell<bool>,
    hc_pend: std::cell::Cell<u64>,
    /// `hc_write_norm`'s per-token tickets (HC_CNT zeroed u32).
    hc_cnt: Option<Buf>,
    /// Time the CPU worker spent computing missed experts (overlaps GPU work).
    pub cpu_time: Duration,
    /// Forwards run again from a MoE combine that gave up waiting for the CPU worker (`finish`).
    pub resumed: std::cell::Cell<usize>,
    /// LoRA overlays already added to the current forward's residual state (one entry per layer).
    lora_applied: std::cell::RefCell<std::collections::HashSet<usize>>,
    /// Routed-expert LoRA factors on the device per layer (`lora_rows`) and their scratch; empty with `lora_host`.
    lora_down: HashMap<usize, Vec<LoraDown>>,
    lora_tmp: Option<Buf>,
    /// An adapter on the old path: routed-expert deltas added on the host (`apply_lora_gpu_down`), no graphs, no
    /// chunked prefill.
    lora_host: bool,
    /// `lora_host`, or the test knob `STRATA_LORA_HOST` (deltas on the host, all else as on the device path; run it
    /// with `STRATA_NO_GRAPH`).
    lora_host_deltas: bool,
    /// MTP drafts (made, accepted).
    pub drafts: (usize, usize),
    /// Acceptance-driven proposal-width controllers (`STRATA_SPEC_ADAPT`): n-gram-sourced proposals (pure
    /// n-gram lane + hybrid n-gram branches) and external-draft proposals.
    ngram_gate: DraftGate,
    ext_gate: DraftGate,
    /// Split model, all parts but the last: seconds from the start of this part's forward until its GPU is done, and
    /// for the copy of its hidden rows to the next part.
    pub split_time: (Duration, Duration),
    /// MTP drafts per speculative step (0 = no draft head). May be lowered after `load`, never raised.
    pub k: usize,
    /// DeltaNet snapshot slots allocated for speculative rollback (from MTP or `--spec-type`).
    nsnap: usize,
    /// Snapshot depth wanted at load (`STRATA_SNAP_MAX` / MTP k). Lazy loads allocate it at the first
    /// non-empty draft (`ensure_snap`); eager loads (multi-part / RPC) allocate it with the layers.
    snap_wanted: usize,
    /// Lazy snapshot allocation failed; drafted bursts stay disabled (plain steps) for this load.
    snap_failed: bool,
    /// Fixed and per-depth bytes of the snapshot buffers, for `ensure_snap`'s funding arithmetic.
    snap_fixed_bytes: usize,
    snap_per_state_bytes: usize,
    /// Prompts shorter than this go through `step` instead of the batched prefill.
    pub short: usize,
    /// Prefill scratch (None: prompts go through `step`).
    pf: Option<prefill::Scratch>,
    pf_auto: Option<PfAuto>,
    pf_arena: Option<Buf>,
    /// Scratch of `step_batch` (`--parallel` above `STEP_ROWS` on a plain dense model).
    bt: Option<Batch>,
    mtp: Option<MtpHead>,
    /// Standalone DFlash parallel block-diffusion draft model (loaded via `--draft-model`).
    dflash: Option<DFlashGpu>,
    /// Standalone external causal LM draft model (e.g. `nvidia/Qwen3.5-4B-Qwen3.8-27B-Draft`, loaded via `--draft-model`).
    ext_draft: Option<Box<GpuModel<'a>>>,
    ext_draft_pend: Vec<u32>,
    /// The drafters an image prompt set aside (`prefill_image_with`); the next text prompt takes them back.
    drafts_off: Option<(Option<MtpHead>, Option<DFlashGpu>, Option<Box<GpuModel<'a>>>)>,
    mhc_ones: Option<Buf>,
    /// Gyro files (`config::Hadamard`): the signs of a hidden row and of an expert's inner row, as floats.
    hada: Option<[Buf; 3]>,
    graph_tag: u64,
    /// Speculative N-gram / lookup cache drafter (standalone or combined with `mtp`/`dflash` via `hybrid_spec_step`).
    pub ngram: Option<crate::ngram::NgramDrafter>,
    /// The layers of this part are `first..first + layers.len()`.
    first: usize,
    /// The part on the next device of a model split by layers (`load_split`): this part's hidden state goes to it
    /// through host memory, and the last part computes the logits. Public calls go to the first part.
    next: Option<Box<GpuModel<'a>>>,
    /// Workers on other machines that run the layers before `first` (`--rpc`), in layer order. Only the first part
    /// holds them: it sends the embeddings through them and goes on with their rows.
    pub rpc: Vec<rpc::Remote>,
    /// The VRAM this part's load left free (`--vram-margin`): what `vram_reserve(None)` keeps free again.
    vram_margin: usize,
    /// The current slot (`load_slots`), whose state the other methods use, and the others' (entry `cur` is stale).
    cur: usize,
    seqs: Vec<Seq>,
    /// Positions each slot's attention KV holds, when the slots' KV grows on demand (`kv_need`); empty when every
    /// KV cache holds `ctx`.
    kv_cap: Vec<usize>,
    /// Positions a growing slot starts with and shrinks back to (`KV_START` or `KV_MIN`).
    kv0: usize,
    /// Per slot (empty when the K/V does not grow): the sliding window its attention sees, 0 for none (`kv_reserve`
    /// opens one when the slot's K/V cannot grow), and the positions the window dropped from the front of its rows.
    /// Position p of a windowed slot is K/V row p - drop; positions stay absolute everywhere else.
    kv_win: Vec<usize>,
    kv_drop: Vec<usize>,
    /// Whether a slot that cannot grow may open such a window (`STRATA_KV_WINDOW=1`); off, it keeps the error.
    kv_window_on: bool,
    /// The (slot, position) of each token of the `step_rows` forward being run (empty otherwise).
    rows: Vec<(usize, usize)>,
    /// Graph keys of the `step_rows` forwards, one per (slot, attention regime) list.
    row_keys: HashMap<Vec<(usize, bool)>, u64>,
    /// Tokens `step_rows` ran, for the placement cadence.
    row_tokens: usize,
    /// Per-layer `[kc, vc]` table of the current `step_rows` rows (`rows_pass` fills it before the graphed
    /// forward; grouped exact attention reads row r of layer i from it). Allocated lazily, sized
    /// `layers * 2 * row_cap` u64.
    rows_kvt: Option<Buf>,
    /// Share of a batch step's or prompt chunk's missed experts that the CPU runs (`prefill_chunk`).
    cpu_frac: f64,
    /// Eligible MoE layers since the last CPU timing sample.
    cpu_unsampled: usize,
    /// Pinned host buffers the part before this one hands its prefill rows over in (`prefill_pipelined`), reused.
    /// Declared after `gpu`, so they are freed after it.
    hand: Vec<Box<dyn crate::backend::SharedHost>>,
}

/// Layer shares of `--split`: one positive number per device, such as `60,40`.
pub fn split_shares(spec: &str, n: usize) -> anyhow::Result<Vec<f64>> {
    let v = spec.split(',').map(|s| s.trim().parse::<f64>().ok().filter(|x| x.is_finite() && *x > 0.0)
        .with_context(|| format!("--split {spec}: `{}` is not a positive number", s.trim()))).collect::<anyhow::Result<Vec<_>>>()?;
    ensure!(v.len() == n, "--split {spec}: {} share(s) for {n} device(s) (give one per device in --device order)", v.len());
    Ok(v)
}

/// The ends of the layer ranges (after a leading 0) of `n` layers split in proportion to `share`.
pub fn split_ends(share: &[f64], n: usize) -> Vec<usize> {
    let total: f64 = share.iter().sum();
    let (mut ends, mut acc) = (vec![0], 0.0);
    for f in share { acc += f; ends.push((acc / total * n as f64).round() as usize); }
    ends
}

fn add_weight(total: &mut usize, t: anyhow::Result<crate::weights::Tensor<'_>>) {
    if let Ok(t) = t { *total += t.data.len(); }
}

/// The weights `load_part` uploads for `range`, and the output head in the last part: every non-expert tensor of
/// those layers' blocks, read off the file so that the list cannot drift from the load. A split part used to count
/// the whole model's weights, so a card with room for two slots saw no room for a second one: two requests then ran
/// one after the other instead of together. Routed experts (`_exps.`) live in the expert cache, not the weights; a
/// looped model's virtual layers share their block's weights, which `lt` uploads once per part; and the draft head
/// (`blk.{n_layer}`) is left out: `--parallel` turns MTP off (`resolve_flags`).
fn part_weight_bytes(m: &Model<'_>, range: std::ops::Range<usize>, last: bool) -> usize {
    let c = &m.cfg;
    let mut layers: Vec<usize> = range.map(|il| c.phys_layer.get(il).copied().unwrap_or(il)).collect();
    layers.sort_unstable();
    layers.dedup();
    let in_part = |name: &str| {
        !name.contains("_exps.")
            && name.strip_prefix("blk.").and_then(|r| r.split_once('.'))
                .and_then(|(il, _)| il.parse::<usize>().ok())
                .is_some_and(|il| layers.binary_search(&il).is_ok())
    };
    // `get` rather than the file's bytes: a repacked or LoRA-baked tensor is uploaded in its new size.
    let mut total: usize = m.w.g.tensors.values().filter(|t| in_part(&t.name))
        .filter_map(|t| m.w.get(&t.name).ok()).map(|t| t.data.len()).sum();
    if last {
        if c.hc_n > 0 {
            for s in ["norm", "down", "up", "inject"] { add_weight(&mut total, m.w.get(&format!("output_hc_{s}.weight"))); }
        } else {
            add_weight(&mut total, m.w.get("output_norm.weight"));
        }
        add_weight(&mut total, m.w.get("output.weight").or_else(|_| m.w.get("token_embd.weight")));
    }
    total
}

/// Host-to-VRAM copy rate of `gpu` in MB/s over the path an expert upload takes (pageable host memory, so a fast
/// link reads as the host's copy rate). The second of two 64 MB copies is timed: the first pays the set-up.
fn copy_rate(gpu: &dyn Backend) -> anyhow::Result<f64> {
    let src = vec![1u8; 64 << 20];
    let buf = gpu.alloc(src.len())?;
    let mut secs = 0.0;
    for _ in 0..2 {
        let t = std::time::Instant::now();
        gpu.htod(&src, &buf, 0)?;
        gpu.sync()?;
        secs = t.elapsed().as_secs_f64();
    }
    Ok(64.0 / secs)
}

fn after_cache_shrink<T>(ready: anyhow::Result<()>, run: impl FnOnce() -> anyhow::Result<T>,
    restore: impl FnOnce() -> anyhow::Result<()>) -> anyhow::Result<T> {
    let result = ready.and_then(|()| run());
    let restored = restore();
    result.and_then(|value| restored.map(|()| value))
}

fn image_reuse_keys(tokens: &[u32], keep: usize, draft_head: bool) -> &[u32] {
    if draft_head { return &[]; }
    &tokens[..keep.min(tokens.len().saturating_sub(1))]
}

pub fn prompt_cache_fnv_bytes(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(0x100000001b3);
    }
}

pub fn prompt_cache_fnv_u64(h: &mut u64, v: u64) {
    prompt_cache_fnv_bytes(h, &v.to_le_bytes());
}

fn prompt_cache_fnv_str(h: &mut u64, s: &str) {
    prompt_cache_fnv_bytes(h, s.as_bytes());
    prompt_cache_fnv_u64(h, 0);
}

fn prompt_cache_fingerprint_from(
    identity: u64, ctx: usize, kv_k: &str, kv_v: &str, dims: &[u64], widths: &[usize],
    model_digest: u64, sidecar_digest: u64,
) -> u64 {
    let mut h = 0xcbf29ce484222325;
    prompt_cache_fnv_u64(&mut h, 2);
    prompt_cache_fnv_u64(&mut h, identity);
    prompt_cache_fnv_u64(&mut h, ctx as u64);
    prompt_cache_fnv_str(&mut h, kv_k);
    prompt_cache_fnv_str(&mut h, kv_v);
    prompt_cache_fnv_u64(&mut h, model_digest);
    prompt_cache_fnv_u64(&mut h, sidecar_digest);
    for &d in dims { prompt_cache_fnv_u64(&mut h, d); }
    for &w in widths { prompt_cache_fnv_u64(&mut h, w as u64); }
    h
}

fn prompt_cache_gguf_digest(g: &crate::gguf::Gguf) -> u64 {
    let mut h = 0xcbf29ce484222325;
    prompt_cache_fnv_u64(&mut h, g.tensors.len() as u64);
    for (name, t) in &g.tensors {
        prompt_cache_fnv_str(&mut h, name);
        prompt_cache_fnv_u64(&mut h, t.ty as u64);
        prompt_cache_fnv_u64(&mut h, t.offset);
        prompt_cache_fnv_u64(&mut h, t.file as u64);
        prompt_cache_fnv_u64(&mut h, t.dims.len() as u64);
        for &d in &t.dims { prompt_cache_fnv_u64(&mut h, d); }
    }
    prompt_cache_fnv_u64(&mut h, g.meta.len() as u64);
    for (k, v) in &g.meta {
        prompt_cache_fnv_str(&mut h, k);
        prompt_cache_fnv_str(&mut h, &format!("{v:?}"));
    }
    h
}

fn prompt_cache_sidecar_digest(g: &crate::gguf::Gguf) -> u64 {
    let Some(k) = g.klsb() else { return 0 };
    let path = k.file_path();
    let mut h = 0xcbf29ce484222325;
    prompt_cache_fnv_bytes(&mut h, path.as_os_str().as_encoded_bytes());
    prompt_cache_fnv_u64(&mut h, 0);
    if let Ok(md) = std::fs::metadata(path) {
        prompt_cache_fnv_u64(&mut h, md.len());
        prompt_cache_fnv_u64(&mut h, md.modified().ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos() as u64));
    }
    h
}

fn prompt_cache_write_entries<W: std::io::Write>(w: &mut W, entries: &[&Parked]) -> anyhow::Result<()> {
    for pk in entries {
        w.write_all(&pk.owner.to_le_bytes())?;
        w.write_all(&(pk.ids.len() as u32).to_le_bytes())?;
        for &id in &pk.ids {
            w.write_all(&id.to_le_bytes())?;
        }
        w.write_all(&(pk.parts.len() as u32).to_le_bytes())?;
        for part in &pk.parts {
            w.write_all(&part.ple_prev[0].to_le_bytes())?;
            w.write_all(&part.ple_prev[1].to_le_bytes())?;
            w.write_all(&(part.slot.len() as u32).to_le_bytes())?;
            for s in &part.slot {
                w.write_all(&(s.len() as u64).to_le_bytes())?;
                w.write_all(s)?;
            }
            w.write_all(&(part.kv.len() as u32).to_le_bytes())?;
            for k in &part.kv {
                w.write_all(&(k.len() as u64).to_le_bytes())?;
                w.write_all(k)?;
            }
        }
    }
    Ok(())
}

fn prompt_cache_read_entries<R: std::io::Read>(r: &mut R, n_entries: usize, file_len: usize, n_parts_expected: usize, ctx: usize) -> anyhow::Result<Vec<Parked>> {
    use anyhow::ensure;
    let mut u4 = [0u8; 4];
    let mut u8b = [0u8; 8];
    let mut loaded = Vec::with_capacity(n_entries);
    for _ in 0..n_entries {
        r.read_exact(&mut u8b)?;
        let owner = u64::from_le_bytes(u8b);
        r.read_exact(&mut u4)?;
        let n_ids = u32::from_le_bytes(u4) as usize;
        ensure!(n_ids > 0 && n_ids <= ctx, "cached sequence length {n_ids} is not in 1..={ctx} (--ctx)");
        let mut ids = Vec::with_capacity(n_ids);
        for _ in 0..n_ids {
            r.read_exact(&mut u4)?;
            ids.push(u32::from_le_bytes(u4));
        }
        r.read_exact(&mut u4)?;
        let n_parts = u32::from_le_bytes(u4) as usize;
        ensure!(n_parts == n_parts_expected, "prompt cache part count {n_parts} != {n_parts_expected}");
        let mut parts = Vec::with_capacity(n_parts);
        for _ in 0..n_parts {
            r.read_exact(&mut u8b)?;
            let p0 = i64::from_le_bytes(u8b);
            r.read_exact(&mut u8b)?;
            let p1 = i64::from_le_bytes(u8b);
            r.read_exact(&mut u4)?;
            let n_slot = u32::from_le_bytes(u4) as usize;
            let mut slot = Vec::with_capacity(n_slot);
            for _ in 0..n_slot {
                r.read_exact(&mut u8b)?;
                let len = u64::from_le_bytes(u8b) as usize;
                ensure!(len <= file_len, "truncated or corrupt");
                let mut buf = vec![0u8; len];
                r.read_exact(&mut buf)?;
                slot.push(buf);
            }
            r.read_exact(&mut u4)?;
            let n_kv = u32::from_le_bytes(u4) as usize;
            let mut kv = Vec::with_capacity(n_kv);
            for _ in 0..n_kv {
                r.read_exact(&mut u8b)?;
                let len = u64::from_le_bytes(u8b) as usize;
                ensure!(len <= file_len, "truncated or corrupt");
                let mut buf = vec![0u8; len];
                r.read_exact(&mut buf)?;
                kv.push(buf);
            }
            parts.push(PartCopy { ple_prev: [p0, p1], slot, kv });
        }
        loaded.push(Parked { ids, owner, parts, sys: false });
    }
    Ok(loaded)
}

impl<'a> GpuModel<'a> {
    /// `chunk`: prefill batch in tokens (0 = no batched prefill). `mtp`: load the MTP draft head (needs `nextn`).
    pub fn load(m: &'a Model<'a>, gpu: Box<dyn Backend>, ctx: usize, chunk: usize, vram_margin: usize, k: usize) -> anyhow::Result<GpuModel<'a>> {
        Self::load_part(m, gpu, ctx, chunk, vram_margin, k, 0..m.cfg.n_layer, 1, None, None, false)
    }

    /// `load` with `n` slots: sequences with their own KV cache and recurrent state each (`ctx` tokens a slot), which
    /// `step_rows` decodes together. No MTP draft head; not for hyper-connection, PLE or QSA models.
    pub fn load_slots(m: &'a Model<'a>, gpu: Box<dyn Backend>, ctx: usize, chunk: usize, vram_margin: usize, n: usize) -> anyhow::Result<GpuModel<'a>> {
        Self::load_part(m, gpu, ctx, chunk, vram_margin, 0, 0..m.cfg.n_layer, n, None, None, false)
    }

    /// `load_split` with the same VRAM margin on every device.
    pub fn load_split(m: &'a Model<'a>, gpus: Vec<Box<dyn Backend>>, ctx: usize, chunk: usize, vram_margin: usize, k: usize, ns: usize) -> anyhow::Result<GpuModel<'a>> {
        let margins = vec![vram_margin; gpus.len()];
        Self::load_split_auto(m, gpus, ctx, chunk, &margins, None, k, ns, None)
    }

    /// `load` with the layers split over `gpus` in proportion to their free VRAM, or to the shares `split` (`--split`,
    /// or the layer counts `calibrate` chose) when given (each device then fills the rest
    /// of its VRAM with expert slots, keeping its entry of `vram_margin` free), and `ns` slots as in `load_slots`.
    pub fn load_split_margins(m: &'a Model<'a>, gpus: Vec<Box<dyn Backend>>, ctx: usize, chunk: usize, vram_margin: &[usize], split: Option<&[f64]>, k: usize, ns: usize) -> anyhow::Result<GpuModel<'a>> {
        Self::load_split_auto(m, gpus, ctx, chunk, vram_margin, split, k, ns, None)
    }

    /// `load_split_margins` with `--chunk dynamic`: `auto` is `(min, max)` tokens of the per-prompt prefill slab,
    /// which then shares its arena with the expert pools (see `pf_set`).
    pub fn load_split_auto(m: &'a Model<'a>, gpus: Vec<Box<dyn Backend>>, ctx: usize, chunk: usize, vram_margin: &[usize], split: Option<&[f64]>, k: usize, ns: usize, auto: Option<(usize, usize)>) -> anyhow::Result<GpuModel<'a>> {
        Self::load_split_from(m, gpus, ctx, chunk, vram_margin, split, k, ns, auto, 0)
    }

    /// `load_split_auto` of the layers `start..` only (the ones before run on `--rpc` workers).
    pub fn load_split_from(m: &'a Model<'a>, gpus: Vec<Box<dyn Backend>>, ctx: usize, chunk: usize, vram_margin: &[usize], split: Option<&[f64]>, k: usize, ns: usize, auto: Option<(usize, usize)>, start: usize) -> anyhow::Result<GpuModel<'a>> {
        ensure!(vram_margin.len() == gpus.len(), "{} VRAM margin(s) for {} device(s)", vram_margin.len(), gpus.len());
        ensure!(split.is_none_or(|s| s.len() == gpus.len()), "{} layer share(s) for {} device(s)", split.map_or(0, |s| s.len()), gpus.len());
        let n = m.cfg.n_layer;
        if gpus.len() == 1 {
            let g = gpus.into_iter().next().unwrap();
            let margin = vram_margin[0];
            let (kk, nn) = if ns > 1 { (0, ns) } else { (k, 1) };
            return Self::load_part(m, g, ctx, chunk, margin, kk, start..n, nn, auto, None, start > 0);
        }
        let rates = gpus.iter().map(|g| copy_rate(g.as_ref())).collect::<anyhow::Result<Vec<_>>>()?;
        let free = gpus.iter().map(|g| Ok(g.mem_info()?.0 as f64)).collect::<anyhow::Result<Vec<_>>>()?;
        let share = split.map_or_else(|| free.clone(), <[f64]>::to_vec);
        let total: f64 = share.iter().sum();
        // ponytail: EAGLE3/DFlash read features across multiple layers into one device's buffers; no drafts when split.
        let k = if gpus.len() > 1 && m.cfg.eagle3.is_some() { crate::say!("EAGLE3 draft head: not available with a multi-GPU layer split, decoding without drafts"); 0 }
            else if gpus.len() > 1 && m.cfg.dflash.is_some() { crate::say!("DFlash draft model: not available with a multi-GPU layer split, decoding without drafts"); 0 }
            else { k };
        let ends: Vec<usize> = split_ends(&share, n - start).into_iter().map(|e| e + start).collect();
        // The PLE layers share one history ring, which lives on one device.
        let ple: Vec<usize> = (0..n).filter(|&il| m.w.layer(il, "ple_key.weight").is_ok()).collect();
        let mut parts = vec![];
        for (i, gpu) in gpus.into_iter().enumerate() {
            let r = ends[i]..ends[i + 1];
            ensure!(!r.is_empty(), "device {i} gets no layers ({:.0}% of {n}, free VRAM {:.0} MB; see --split)", 100.0 * share[i] / total, free[i] / 1048576.0);
            ensure!(ple.iter().all(|il| r.contains(il)) || !ple.iter().any(|il| r.contains(il)), "the PLE layers would be split across devices");
            crate::say!("{} ({}): layers {}..{}, host-to-VRAM copy {:.0} MB/s", gpu.device(), gpu.name(), r.start, r.end, rates[i]);
            parts.push(Self::load_part(m, gpu, ctx, chunk, vram_margin[i], k, r, ns, auto, None, true)?);
        }
        if auto.is_some() {
            // A part without its arena sized its prefill buffers for its fixed chunk, so it cannot grow with the
            // others: then every part keeps its resting chunk.
            if parts.iter().any(|p| p.pf_auto.is_none()) {
                if parts.iter().any(|p| p.pf_auto.is_some()) {
                    crate::say!("--chunk dynamic: not every device got its expert arena, so this load runs a fixed chunk");
                }
                for p in &mut parts { p.pf_auto = None; }
            }
            let max = parts.iter().filter_map(|p| p.pf_auto).map(|a| a.max).min().unwrap_or(chunk);
            for p in &mut parts { if let Some(a) = p.pf_auto.as_mut() { a.max = max; } }
        }
        // Every part holds the state of every slot (a part short of VRAM takes fewer).
        let fit: Vec<usize> = parts.iter().map(|p| p.slots()).collect();
        ensure!(fit.iter().all(|&s| s == fit[0]), "--parallel {ns}: the devices fit {fit:?} slots; lower --parallel or --ctx");
        // One draft length for every part: each caps it by its own backend's verify rows.
        let k = parts.iter().map(|p| p.k).min().unwrap();
        let nsnap = parts.iter().map(|p| p.nsnap).min().unwrap();
        let snap_wanted = parts.iter().map(|p| p.snap_wanted).min().unwrap();
        for p in &mut parts { p.k = k; p.nsnap = nsnap; p.snap_wanted = snap_wanted; }
        let mut it = parts.into_iter().rev();
        let mut acc = it.next().unwrap();
        for mut p in it { p.next = Some(Box::new(acc)); acc = p; }
        Ok(acc)
    }

    fn load_part(m: &'a Model<'a>, gpu: Box<dyn Backend>, ctx: usize, chunk: usize, vram_margin: usize, k: usize, range: std::ops::Range<usize>, ns: usize, auto: Option<(usize, usize)>, pool_override: Option<usize>, snap_eager: bool) -> anyhow::Result<GpuModel<'a>> {
        Self::load_part_snap(m, gpu, ctx, chunk, vram_margin, k, range, ns, auto, std::env::var_os("STRATA_SPEC_SNAP").is_some(), pool_override, snap_eager)
    }

    /// `load_part` with the verify snapshots of n-gram drafts on or off (`snap`) instead of `STRATA_SPEC_SNAP`.
    /// `pool_override` sets this part's expert-pool budget verbatim instead of deriving it from free VRAM (a nested
    /// standalone draft model's load passes the reserve its host part made for it).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_part_snap(m: &'a Model<'a>, gpu: Box<dyn Backend>, ctx: usize, chunk: usize, vram_margin: usize, k: usize, range: std::ops::Range<usize>, ns: usize, auto: Option<(usize, usize)>, snap: bool, pool_override: Option<usize>, snap_eager: bool) -> anyhow::Result<GpuModel<'a>> {
        ensure!((1..=255).contains(&ns), "--parallel {ns}: 1 to 255 slots");
        if m.cfg.arch == "minicpm5_moe" {
            ensure!(gpu.name() == "cuda", "MiniCPM5 GPU execution currently requires CUDA");
            ensure!(k == 0 || m.cfg.dflash.is_some(), "MiniCPM5 speculation currently supports only the DFlash draft model; MTP (--mtp without --draft-model) is not implemented");
        }
        let last = range.end == m.cfg.n_layer;
        // `STRATA_DRAFT_POOL_MB`: an explicit expert-pool budget for a nested standalone draft model. The draft's
        // pools are starved today (the host's derived budget + margin consume the card), leaving every draft expert
        // on the CPU; the value reserves room in this part's derived budget and is the draft's own budget.
        let draft_pool = if k > 0 && last && ns == 1 && m.draft_model.is_some() {
            std::env::var("STRATA_DRAFT_POOL_MB").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&mb| mb > 0).map(|mb| mb << 20)
        } else {
            None
        };
        let row_cap = crate::cpu_worker::TMAX.max(gpu.tree_verify_rows());
        // Every allocation on this device keeps the margin free, the K/V growth and scratch after the load included.
        // A margin larger than the card asks for no resident experts (the tests pass `usize::MAX / 2` for it); as a floor
        // it would refuse the weights and scratch too, so it only sets the budget there, and the after-load check below skips.
        let floor_on = crate::backend::margin_floor() && gpu.mem_info().is_ok_and(|(_, total)| vram_margin < total);
        if floor_on { gpu.set_vram_margin(vram_margin); }
        if let Some(t) = m.w.g.tensors.values().find(|t| !cpu_only(&t.name)
            && GgmlType::from_u32(t.ty).is_ok_and(|ty| !ty.gpu(gpu.name()) && !f32_up(&t.name, ty))) {
            anyhow::bail!("tensor {} has type {}, which the {} backend does not support yet", t.name, GgmlType::from_u32(t.ty)?.name(), gpu.name());
        }
        let c = &m.cfg;
        if m.w.g.klsb().is_some() && !gpu.supports_klsb() {
            static WARN: std::sync::Once = std::sync::Once::new();
            WARN.call_once(|| crate::say!("warning: a KLSB sidecar is attached, but the {} backend has no exact KLSB kernel path; Q4_0 tensors use the existing lossy kernels", gpu.name()));
        }
        // The dense weights come from 64 MiB chunks on HIP (2 MiB rounding; see `arena`). The chunks may drop after
        // the load: every view holds its chunk in the `Buf`'s keepalive.
        let arena = arena::WeightArena::new(&*gpu);
        let upload_weight = |t: &crate::weights::Tensor| -> anyhow::Result<GpuTensor> {
            let mut gt = arena.upload(&*gpu, t)?;
            if let Some(ks) = m.klsb_slice(t) { gpu.attach_klsb(&mut gt, &ks)?; }
            // Canonical BF16 mode (§2.6): a native BF16 tensor's bytes are exactly the decoded
            // BF16 layout the exact tree kernels read, so mark it decoded and every dense GEMV/
            // GEMM over it runs the canonical 32-lane tree with in-kernel BF16 activation rounding.
            if crate::model::canonical_bf16_asked() && gpu.supports_klsb() && t.ty == GgmlType::BF16 && t.cols % 32 == 0 {
                gt.klsb_decoded = true;
            } else if crate::model::canonical_bf16_asked() && t.ty == GgmlType::BF16 && t.cols % 32 != 0 {
                // Fail loud, not silent: this tensor stays on the non-canonical kernels (§2.6).
                static WARN_UNALIGNED: std::sync::Once = std::sync::Once::new();
                WARN_UNALIGNED.call_once(|| crate::say!("warning: STRATA_CANONICAL_BF16 set but a BF16 tensor has cols not a multiple of 32; it runs non-canonical kernels"));
            }
            Ok(gt)
        };
        let up = |name: &str| -> anyhow::Result<GpuTensor> { upload_weight(&m.w.get(name)?) };
        let auto_min = auto.map_or(0, |(min, _)| min);
        let auto = auto.filter(|&(min, _)| chunk >= min && chunk > 0);
        let auto_given = auto.is_some();
        let arena_ok = auto.is_some() && Self::arena_possible(m, ns);
        let auto = auto.filter(|_| arena_ok);
        let chunk = match (auto_given, arena_ok) {
            (true, false) => {
                let chunk = chunk.max(4096.min(ctx));
                crate::say!("--chunk dynamic: no arena for this model, so the chunk stays {chunk}");
                chunk
            }
            (false, false) if auto_min > chunk => {
                crate::say!("--chunk dynamic: the chunk {chunk} is below the dynamic minimum {auto_min}, so this load has no arena");
                chunk
            }
            _ => chunk,
        };
        let lt_cache = std::cell::RefCell::new(HashMap::<(usize, String), GpuTensor>::new());
        let lt = |il: usize, s: &str| -> anyhow::Result<GpuTensor> {
            let p = c.phys_layer.get(il).copied().unwrap_or(il);
            if p != il && !m.w.g.tensors.contains_key(&format!("blk.{il}.{s}")) {
                if let Some(cached) = lt_cache.borrow().get(&(p, s.to_string())) {
                    return Ok(cached.clone());
                }
            }
            let gt = upload_weight(&m.w.layer(il, s)?)?;
            lt_cache.borrow_mut().insert((p, s.to_string()), gt.clone());
            Ok(gt)
        };
        let mhc_rows = chunk.min(ctx).max(TMAX);
        let mhc_cache = std::cell::RefCell::new(HashMap::<(usize, String), MhcRouter>::new());
        let mhc_load = |il: usize, prefix: &str| -> anyhow::Result<MhcRouter> {
            let p = c.phys_layer.get(il).copied().unwrap_or(il);
            if p != il && !m.w.g.tensors.contains_key(&format!("blk.{il}.{prefix}.weight")) {
                if let Some(cached) = mhc_cache.borrow().get(&(p, prefix.to_string())) {
                    return Ok(cached.clone());
                }
            }
            let weight = lt(il, &format!("{prefix}.weight"))?;
            let bias = m.w.layer(il, &format!("{prefix}.bias"))?.to_f32();
            let out_dim = bias.len();
            let buf = gpu.zeros::<f32>(32 + mhc_rows * out_dim.max(24))?;
            gpu.put(&bias, &buf, 0)?;
            let router = MhcRouter { weight, buf, out_dim };
            mhc_cache.borrow_mut().insert((p, prefix.to_string()), router.clone());
            Ok(router)
        };
        let hc_read = |p: &str| -> anyhow::Result<HcRead> {
            let t = |s: &str| up(&format!("{p}{s}.weight"));
            Ok(HcRead { norm: t("norm")?, down: t("down")?, up: t("up")?, inject: t("inject").ok() })
        };
        let hcn = c.hc_n.max(1);
        if c.hc_n > 0 && !c.is_moe() { bail!("hyper-connections without MoE are not supported on the GPU"); }
        let (free0, _) = gpu.mem_info()?;
        let (dk, nk, nv) = (c.ssm_d_state, c.ssm_n_group, c.ssm_dt_rank);
        let channels = c.ssm_d_inner + 2 * nk * dk;
        let kv = c.n_head_kv * c.head_dim;
        // Several slots of a model without experts: each slot's attention KV starts at KV_START positions and doubles
        // when a request needs more (`kv_need`), up to `ctx`, so that short requests do not each hold `ctx` of VRAM.
        // A host-RAM KV layer (STRATA_KV_HOST) keeps its `ctx`: growing allocates in VRAM.
        // `STRATA_KV_GROW_MOE=1` grows the one slot of a model with experts too (the expert slots give up what the KV
        // takes); with `--parallel` each slot of such a model keeps `ctx`.
        let grow_one = ns == 1 && std::env::var_os("STRATA_KV_GROW_MOE").is_some_and(|v| v != "0");
        let grow = (ns > 1 && !c.is_moe() || grow_one) && ctx > KV_START
            && !(0..c.n_layer).any(crate::host_attn::on_host);
        let mut kv0 = if grow { KV_START } else { ctx };
        // The slots' live state stays in VRAM; more slots than fit would end the load out of memory. A dense model's
        // state may take the VRAM its weights leave (less 512 MB of scratch); an MoE's at most half, so that the other
        // half holds experts. A request past the slots waits for one (`serve_slots`).
        // ponytail: Vulkan keeps each slot's saved state in VRAM too (no `host_buf`), not counted here.
        let ns = if ns > 1 {
            let lay = &c.layers[range.clone()];
            let per = |kv0: usize| lay.iter().map(|&k| if k == LayerKind::Delta { 4 * ((c.ssm_conv - 1) * channels + nv * c.ssm_dv() * dk) } else { 2 * (gpu.kv_words(kv0 * kv, c.head_dim) + gpu.kv_words_v(kv0 * kv, c.head_dim)) }).sum::<usize>();
            let w = part_weight_bytes(m, range.clone(), last);
            let room = free0.saturating_sub(w + vram_margin + (1 << 29)) / if c.is_moe() { 2 } else { 1 };
            // Short of VRAM for every slot (a BF16 4B on 12 GB): start at KV_MIN positions, which holds a short chat.
            if grow && room / per(kv0).max(1) < ns { kv0 = KV_MIN; }
            let fit = (room / per(kv0).max(1)).clamp(1, ns);
            if fit < ns { crate::say!("--parallel {ns}: the state of {fit} slots fits in VRAM; the other requests wait for a free slot"); }
            fit
        } else { ns };
        let qsa_on = c.idx_top_k > 0 && (0..c.n_layer).any(|il| m.w.layer(il, "indexer.k_proj.weight").is_ok());
        if qsa_on { ensure!(c.idx_head_dim == QSA_D && c.idx_n_head == QSA_H, "QSA indexer: {} heads of {} (the GPU kernels take {QSA_H} of {QSA_D})", c.idx_n_head, c.idx_head_dim); }

        let k = k.min(gpu.verify_rows() - 1);
        // The draft head goes with the last layers (a split model's last part): it reads their hidden rows.
        let mtp = k > 0 && c.n_nextn > 0 && range.end == c.n_layer;
        // `STRATA_SNAP_MAX` bounds the snapshot depth (and with it, on DeltaNet models, the speculative burst cap
        // and the per-layer snapshot buffers). The buffers themselves are allocated after the expert pool is
        // fitted (below), funded from what the pool leaves above the reserve, so this cap only bounds burst
        // width now — it no longer trades against expert-pool slots.
        let snap_cap = std::env::var("STRATA_SNAP_MAX").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(SNAP_MAX).clamp(1, SNAP_MAX);
        let snap_wanted = if k > 0 {
            k.min(snap_cap)
        } else if snap {
            snap_cap.min(gpu.verify_rows() - 1)
        } else {
            0
        };
        let load_layer = |il: usize, kind: LayerKind| -> anyhow::Result<Layer> {
            let mixer = if kind == LayerKind::Delta {
                Mixer::Delta {
                    qkv: lt(il, "attn_qkv.weight")?, gate: lt(il, "attn_gate.weight")?, beta: lt(il, "ssm_beta.weight")?,
                    alpha: lt(il, "ssm_alpha.weight")?, dt_bias: lt(il, "ssm_dt.bias")?, a: lt(il, "ssm_a")?,
                    conv_w: lt(il, "ssm_conv1d.weight")?, norm: lt(il, "ssm_norm.weight")?, out: lt(il, "ssm_out.weight")?,
                    conv: (0..ns).map(|_| gpu.zeros::<f32>((c.ssm_conv - 1) * channels)).collect::<anyhow::Result<_>>()?,
                    s: (0..ns).map(|_| gpu.zeros::<f32>(nv * c.ssm_dv() * dk)).collect::<anyhow::Result<_>>()?,
                    // Eager loads allocate the snapshot buffers with the layers; lazy loads defer them to
                    // the first non-empty draft (`ensure_snap`), after the expert pool is fitted, so they
                    // never tax the pool when drafts never engage.
                    snap: if snap_eager && snap_wanted > 0 {
                        let stride = gpu.delta_snap_stride().max(1);
                        Some((
                            gpu.zeros::<f32>(snap_wanted * (c.ssm_conv - 1) * channels)?,
                            gpu.zeros::<f32>(snap_wanted.div_ceil(stride) * c.ssm_d_inner * dk)?,
                            gpu.zeros::<f32>(TMAX * channels)?,
                            gpu.zeros::<f32>(TMAX * nv)?,
                            gpu.zeros::<f32>(TMAX * nv)?,
                        ))
                    } else { None },
                }
            } else {
                let qsa_layer = qsa_on && il < c.n_layer && m.w.layer(il, "indexer.k_proj.weight").is_ok();
                // The MTP head's layer keeps its cache in VRAM (see `mtp_forward`): its verify rows decode on the GPU.
                let head = il >= c.n_layer;
                // The CPU attention runs only for a dense layer on the host: not a sparse one, no sinks and no window
                // (the decode path tests the same conditions), and not with the KV window dropping positions.
                let cpu_reads = !head && !qsa_layer && !c.attn_sinks && !c.swa.get(il).copied().unwrap_or(false)
                    && !std::env::var_os("STRATA_KV_WINDOW").is_some_and(|v| v != "0");
                Mixer::Attn {
                    q: lt(il, "attn_q.weight")?, k: lt(il, "attn_k.weight")?, v: lt(il, "attn_v.weight")?,
                    qn: if c.arch == "minicpm5_moe" { None } else { Some(lt(il, "attn_q_norm.weight")?) },
                    kn: if c.arch == "minicpm5_moe" { None } else { Some(lt(il, "attn_k_norm.weight")?) },
                    gate: if c.arch == "minicpm5_moe" { Some(lt(il, "attn_gate.weight")?) } else { None },
                    o: lt(il, "attn_output.weight")?,
                    sink: if c.attn_sinks { Some(lt(il, "attn_sinks.weight")?) } else { None },
                    kc: (0..ns).map(|_| if head { gpu.alloc(gpu.kv_words(kv0 * kv, c.head_dim) * 2) } else { kv_alloc(gpu.as_ref(), il, gpu.kv_words(kv0 * kv, c.head_dim) * 2, cpu_reads) }).collect::<anyhow::Result<_>>()?,
                    vc: (0..ns).map(|_| if head { gpu.alloc(gpu.kv_words_v(kv0 * kv, c.head_dim) * 2) } else { kv_alloc(gpu.as_ref(), il, gpu.kv_words_v(kv0 * kv, c.head_dim) * 2, cpu_reads) }).collect::<anyhow::Result<_>>()?,
                    qsa: if qsa_layer {
                        Some(Qsa {
                            kp: lt(il, "indexer.k_proj.weight")?, qp: lt(il, "indexer.q_proj.weight")?,
                            kn: lt(il, "indexer.k_norm.weight")?, qn: lt(il, "indexer.q_norm.weight")?,
                            // Rows of 128 floats per position, as the KV rows (`kv_bufs`): ctx / 4 blocks of 512.
                            pool: (0..ns).map(|_| gpu.zeros::<f32>(ctx * QSA_D / QSA_POOL)).collect::<anyhow::Result<_>>()?, ring: (4 * il * QSA_RING) as u64,
                        })
                    } else { None },
                }
            };
            let ffn = if c.is_moe_layer(il) {
                let shared = if m.w.layer(il, "ffn_up_shexp.weight").is_ok() {
                    Some(Shared {
                        gate_inp: lt(il, "ffn_gate_inp_shexp.weight").ok(), gate: lt(il, "ffn_gate_shexp.weight")?,
                        up: lt(il, "ffn_up_shexp.weight")?, down: lt(il, "ffn_down_shexp.weight")?,
                    })
                } else { None };
                Ffn::Moe { router: lt(il, "ffn_gate_inp.weight")?, shared, bias: if c.arch == "minicpm5_moe" { Some(lt(il, "exp_probs_b.bias")?) } else { None } }
            } else {
                Ffn::Dense { gate: lt(il, "ffn_gate.weight")?, up: lt(il, "ffn_up.weight")?, down: lt(il, "ffn_down.weight")? }
            };
            let hc = if c.hc_n > 0 { Some([hc_read(&format!("blk.{il}.hc_attn_"))?, hc_read(&format!("blk.{il}.hc_ffn_"))?]) } else { None };
            let mk = c.mhc_layer_kinds.get(il).copied().unwrap_or(0);
            let mhc = if c.mhc_streams > 0 && mk != 0 {
                Some((mk, mhc_load(il, "mhc_attn")?, mhc_load(il, "mhc_ffn")?))
            } else {
                None
            };
            let ple = if m.w.layer(il, "ple_key.weight").is_ok() {
                let kw = m.w.layer(il, "ple_conv1d.weight")?;
                let conv = gpu.zeros::<f32>(kw.rows * kw.cols)?;
                gpu.put(&kw.to_f32(), &conv, 0)?;
                Some(Ple {
                    key: lt(il, "ple_key.weight")?, value: lt(il, "ple_value.weight")?, norm_key: lt(il, "ple_norm_key.weight")?,
                    norm_query: lt(il, "ple_norm_query.weight")?, norm_conv: lt(il, "ple_norm_conv.weight")?,
                    conv: GpuTensor::new(GgmlType::F32, kw.rows, kw.cols, conv),
                })
            } else { None };
            let (attn_norm, post_norm) = if hc.is_some() { (None, None) } else { (Some(lt(il, "attn_norm.weight")?), Some(lt(il, "post_attention_norm.weight")?)) };
            Ok(Layer { attn_norm, post_norm, hc, mhc, ple, mixer, ffn })
        };
        let layers = range.clone().map(|il| load_layer(il, c.layers[il])).collect::<anyhow::Result<Vec<_>>>()?;
        let (output_norm, output_hc) = if !last { (None, None) } else if c.hc_n > 0 { (None, Some(hc_read("output_hc_")?)) } else { (Some(up("output_norm.weight")?), None) };
        let ple_ring = if c.n_embd_ple > 0 {
            Some((0..ns).map(|_| Ok((gpu.zeros::<f32>(16 * hcn * c.n_embd)?, gpu.zeros::<f32>(16 * hcn * c.n_embd)?))).collect::<anyhow::Result<Vec<_>>>()?)
        } else { None };
        let output = if last {
            let name = if m.w.get("output.weight").is_ok() { "output.weight" } else { "token_embd.weight" };
            Some(up(name)?)
        } else { None };
        let dflash = if k > 0 && last && ns == 1 {
            if let Some(dc) = c.dflash.clone() {
                dflash_check(m, &dc, gpu.name())?;
                let df_kv = dc.n_head_kv * dc.head_dim;
                let df_q = dc.n_head * dc.head_dim;
                let df_attp = dc.n_head * ATT_SPLITS * (dc.head_dim + 2);
                let mut dl_layers = Vec::with_capacity(dc.n_layer);
                for il in 0..dc.n_layer {
                    let df_lt = |s: &str| -> anyhow::Result<GpuTensor> {
                        let t = m.w.get(&format!("dflash.blk.{il}.{s}.weight"))?;
                        let mut gt = if t.ty == GgmlType::F16 { gpu.upload(&t)? } else { gpu.upload_raw(&t)? };
                        if let Some(ks) = m.klsb_slice(&t) { gpu.attach_klsb(&mut gt, &ks)?; }
                        Ok(gt)
                    };
                    dl_layers.push(DFlashLayer {
                        attn_norm: df_lt("attn_norm")?,
                        q: df_lt("attn_q")?,
                        k: df_lt("attn_k")?,
                        v: df_lt("attn_v")?,
                        qn: df_lt("attn_q_norm")?,
                        kn: df_lt("attn_k_norm")?,
                        o: df_lt("attn_output")?,
                        post_norm: df_lt("ffn_norm")?,
                        gate: df_lt("ffn_gate")?,
                        up: df_lt("ffn_up")?,
                        down: df_lt("ffn_down")?,
                        attn_conv: if dc.conv_kernel_size > 0 {
                            Some(DFlashConv { base: df_lt("attn_conv_base")?, proj: df_lt("attn_conv_proj")? })
                        } else { None },
                        mlp_conv: if dc.conv_kernel_size > 0 {
                            Some(DFlashConv { base: df_lt("mlp_conv_base")?, proj: df_lt("mlp_conv_proj")? })
                        } else { None },
                        kc: (0..ns).map(|_| gpu.zeros::<u16>(gpu.kv_words(ctx * df_kv, dc.head_dim))).collect::<anyhow::Result<_>>()?,
                        vc: (0..ns).map(|_| gpu.zeros::<u16>(gpu.kv_words_v(ctx * df_kv, dc.head_dim))).collect::<anyhow::Result<_>>()?,
                        is_swa: dc.layer_swa.get(il).copied().unwrap_or(false),
                    });
                }
                let swa_cnt = dl_layers.iter().filter(|l| l.is_swa).count();
                let markov = if dc.sample_from_anchor && m.w.get("dflash.markov_w1.weight").is_ok() && m.w.get("dflash.markov_w2.weight").is_ok() {
                    let w1t = m.w.get("dflash.markov_w1.weight")?;
                    let w2t = m.w.get("dflash.markov_w2.weight")?;
                    anyhow::ensure!(w1t.ty == w2t.ty && w1t.cols == w2t.cols && w1t.rows == w2t.rows && w2t.rows == c.n_vocab,
                        "DSpark markov weights: w1 {}x{} {}, w2 {}x{} {}, target vocab {}", w1t.cols, w1t.rows, w1t.ty.name(), w2t.cols, w2t.rows, w2t.ty.name(), c.n_vocab);
                    let rank = w1t.cols;
                    let conf = match m.w.get("dflash.conf_proj.weight") {
                        Ok(ct) => {
                            let mut cw = vec![0f32; ct.cols];
                            let rb = ct.row_bytes();
                            anyhow::ensure!(ct.rows == 1 && rb <= ct.data.len() && cw.len() == dc.n_embd + rank,
                                "DSpark conf_proj.weight: {}x{} {}, expected {} features (n_embd {} + rank {})",
                                ct.cols, ct.rows, ct.ty.name(), dc.n_embd + rank, dc.n_embd, rank);
                            crate::quant::dequant_row(ct.ty, &ct.data[..rb], &mut cw);
                            let cb = match m.w.get("dflash.conf_proj.bias") {
                                Ok(bt) => {
                                    anyhow::ensure!(bt.ty == GgmlType::F32 && bt.data.len() >= 4,
                                        "DSpark conf_proj.bias: {} {} bytes", bt.ty.name(), bt.data.len());
                                    f32::from_le_bytes(bt.data[..4].try_into().unwrap())
                                }
                                Err(_) => 0.0,
                            };
                            Some((cw, cb))
                        }
                        Err(_) => None,
                    };
                    Some(DSparkMarkov {
                        w1_ty: w1t.ty,
                        w1_raw: w1t.data.to_vec(),
                        w2: up("dflash.markov_w2.weight")?,
                        rank,
                        w1buf: gpu.zeros::<f32>(rank)?,
                        bias: gpu.zeros::<f32>(c.n_vocab)?,
                        amax: gpu.zeros::<i32>(1)?,
                        conf,
                    })
                } else { None };
                // The DSpark markov bias spans the whole target vocab, so it cannot be added to shortlist-narrowed
                // logits: with a markov head the shortlist stays off.
                let short = if markov.is_some() { None } else { build_shortlist(m, &*gpu, output.as_ref())? };
                let has_short = short.is_some();
                let selector = if dc.selector_rank > 0 {
                    let pt = m.w.get("dflash.selector.pred_codebook.weight")?;
                    let st = m.w.get("dflash.selector.succ_codebook.weight")?;
                    Some(DFlash2Selector {
                        hidden_proj: up("dflash.selector.hidden_proj.weight")?,
                        h_proj: gpu.zeros::<f32>(TMAX * dc.selector_rank)?,
                        pred_raw: pt.data.to_vec(),
                        pred_ty: pt.ty,
                        succ_raw: st.data.to_vec(),
                        succ_ty: st.ty,
                        rank: dc.selector_rank,
                        top_k: dc.selector_top_k.max(1),
                    })
                } else { None };
                let conv_dyn_len = if dc.conv_kernel_size > 0 && dc.conv_group_size > 0 {
                    TMAX * 2 * dc.conv_kernel_size * (dc.n_embd / dc.conv_group_size)
                } else { 1 };
                crate::detail!(
                    "DFlash{} block-diffusion drafter loaded: {} layers (SWA={swa_cnt}, full={}), block_size={}, k={k}, w={}, target_layers={:?}, markov_rank={}, conf_head={}",
                    if selector.is_some() { "2" } else { "" },
                    dc.n_layer,
                    dc.n_layer - swa_cnt,
                    dc.block_size,
                    dl_layers.first().map_or("?", |l| l.q.ty.name()),
                    dc.target_layer_ids,
                    markov.as_ref().map_or(0, |mk| mk.rank),
                    markov.as_ref().is_some_and(|mk| mk.conf.is_some()),
                );
                Some(DFlashGpu {
                    fc: up("dflash.fc.weight")?,
                    hidden_norm: up("dflash.hidden_norm.weight")?,
                    norm: up("dflash.norm.weight")?,
                    layers: dl_layers,
                    feat: gpu.zeros::<f32>(TMAX * dc.target_layer_ids.len() * c.n_embd)?,
                    // hc_mix indexes its gate buffer per position (g[t*hc*n + c*n + i]), so it needs
                    // TMAX rows; 12.0 => sigmoid ~ 1 => plain stream mean.
                    dfg: { let n = (TMAX * c.hc_n * c.n_embd).max(1); let b = gpu.zeros::<f32>(n)?; gpu.put(&vec![12.0f32; n], &b, 0)?; b },
                    dfm: gpu.zeros::<f32>(TMAX * c.n_embd)?,
                    th: gpu.zeros::<f32>(TMAX * dc.n_embd)?,
                    x: gpu.zeros::<f32>(TMAX * dc.n_embd)?,
                    h: gpu.zeros::<f32>(TMAX * dc.n_embd)?,
                    h2: gpu.zeros::<f32>(if dc.conv_kernel_size > 0 { TMAX * dc.n_embd } else { 1 })?,
                    conv_dyn: gpu.zeros::<f32>(conv_dyn_len)?,
                    q: gpu.zeros::<f32>(TMAX * df_q)?,
                    k: gpu.zeros::<f32>(dc.n_layer.max(1) * TMAX * df_kv)?,
                    k_ctx: gpu.zeros::<f32>(dc.n_layer.max(1) * TMAX * df_kv)?,
                    v_ctx: gpu.zeros::<f32>(dc.n_layer.max(1) * TMAX * df_kv)?,
                    att: gpu.zeros::<f32>(TMAX * df_q)?,
                    attp: gpu.zeros::<f32>(TMAX * df_attp)?,
                    ge: gpu.zeros::<f32>(TMAX * dc.n_ff)?,
                    ue: gpu.zeros::<f32>(TMAX * dc.n_ff)?,
                    ctx_step: gpu.zeros::<i32>(2 * TMAX)?,
                    step_swa: gpu.zeros::<i32>(2 * TMAX)?,
                    step_full: gpu.zeros::<i32>(2 * TMAX)?,
                    selector,
                    markov,
                    pos: 0,
                    pend_ctx: 0,
                    short,
                    short_oob: std::cell::Cell::new(0),
                    use_short: std::cell::Cell::new(has_short),
                    cur_block: std::cell::Cell::new(dc.block_size),
                    low_streak: std::cell::Cell::new(0),
                    gate: std::cell::Cell::new(DraftGate::default()),
                    cfg: dc,
                })
            } else { None }
        } else { None };
        let mtp_head = if mtp {
            let il = c.n_layer;
            if let Some(ec) = c.eagle3.clone() {
                let eg_kv = ec.n_head_kv * ec.head_dim;
                let layer = Layer {
                    attn_norm: None,
                    post_norm: Some(lt(il, "post_attention_norm.weight")?),
                    hc: None,
                    mhc: None,
                    ple: None,
                    mixer: Mixer::Attn {
                        q: lt(il, "attn_q.weight")?,
                        k: lt(il, "attn_k.weight")?,
                        v: lt(il, "attn_v.weight")?,
                        qn: Some(lt(il, "nextn.enorm.weight")?),
                        kn: Some(lt(il, "nextn.hnorm.weight")?),
                        gate: None,
                        o: lt(il, "attn_output.weight")?,
                        // The head's cache stays in VRAM: its verify rows decode on the GPU, and a host-backed head
                        // would run its whole cache on the CPU every step (see `mtp_forward`).
                        kc: (0..ns).map(|_| gpu.alloc(gpu.kv_words(ctx * eg_kv, ec.head_dim) * 2)).collect::<anyhow::Result<_>>()?,
                        vc: (0..ns).map(|_| gpu.alloc(gpu.kv_words_v(ctx * eg_kv, ec.head_dim) * 2)).collect::<anyhow::Result<_>>()?,
                        qsa: None,
                        sink: None,
                    },
                    ffn: Ffn::Dense {
                        gate: lt(il, "ffn_gate.weight")?,
                        up: lt(il, "ffn_up.weight")?,
                        down: lt(il, "ffn_down.weight")?,
                    },
                };
                let attp_len = ec.n_head * ATT_SPLITS * (ec.head_dim + 2);
                let eg = Eagle3Gpu {
                    fc: lt(il, "eagle3.fc.weight")?,
                    output: lt(il, "eagle3.output.weight")?,
                    feat: gpu.zeros::<f32>(TMAX * 3 * c.n_embd)?,
                    cur_g: gpu.zeros::<f32>(TMAX * c.n_embd)?,
                    q: gpu.zeros::<f32>(TMAX * ec.n_head * ec.head_dim)?,
                    k: gpu.zeros::<f32>(TMAX * eg_kv)?,
                    v: gpu.zeros::<f32>(TMAX * eg_kv)?,
                    att: gpu.zeros::<f32>(TMAX * ec.n_head * ec.head_dim)?,
                    attp: gpu.zeros::<f32>(TMAX * attp_len)?,
                    ge: gpu.zeros::<f32>(TMAX * ec.n_ff)?,
                    ue: gpu.zeros::<f32>(TMAX * ec.n_ff)?,
                    cfg: ec,
                };
                Some(MtpHead {
                    layer,
                    eh_proj: None,
                    enorm: lt(il, "nextn.enorm.weight")?,
                    hnorm: lt(il, "nextn.hnorm.weight")?,
                    head_norm: Some(lt(il, "nextn.shared_head_norm.weight")?),
                    hc_head: None,
                    worker: None,
                    step_buf: gpu.zeros::<i32>(2 * TMAX)?,
                    emb: gpu.zeros::<f32>(TMAX * c.n_embd)?,
                    eh: gpu.zeros::<f32>(TMAX * 2 * c.n_embd)?,
                    x: gpu.zeros::<f32>(TMAX * c.n_embd)?,
                    pos: 0,
                    eagle: Some(eg),
                    saved_x: gpu.zeros::<f32>(c.n_embd)?,
                    pend: vec![],
                    adapt_window: 0x0FFF,
                    adapt_skip: 0,
                    short: None,
                    short_oob: std::cell::Cell::new(0),
                    use_short: std::cell::Cell::new(false),
                })
            } else {
                let short = build_shortlist(m, &*gpu, output.as_ref())?;
                let has_short = short.is_some();
                Some(MtpHead {
                    layer: load_layer(il, LayerKind::Attn)?,
                    eh_proj: Some(lt(il, "nextn.eh_proj.weight")?),
                    enorm: lt(il, "nextn.enorm.weight")?,
                    hnorm: lt(il, "nextn.hnorm.weight")?,
                    head_norm: if c.hc_n > 0 { None } else { Some(lt(il, "nextn.shared_head_norm.weight")?) },
                    hc_head: if c.hc_n > 0 { Some(hc_read(&format!("blk.{il}.nextn.hc_head_"))?) } else { None },
                    // A dense head never raises the worker's mailbox: a worker there would wait on it forever (#141).
                    worker: if c.is_moe_layer(c.n_layer) { Some(CpuWorker::new(m, &*gpu, vec![c.n_layer])?) } else { None },
                    step_buf: gpu.zeros::<i32>(2 * TMAX)?,
                    emb: gpu.zeros::<f32>(TMAX * c.n_embd)?,
                    eh: gpu.zeros::<f32>(TMAX * 2 * hcn * c.n_embd)?,
                    x: gpu.zeros::<f32>(TMAX * hcn * c.n_embd)?,
                    pos: 0,
                    eagle: None,
                    saved_x: gpu.zeros::<f32>(hcn * c.n_embd)?,
                    pend: vec![],
                    adapt_window: 0x0FFF,
                    adapt_skip: 0,
                    short,
                    short_oob: std::cell::Cell::new(0),
                    use_short: std::cell::Cell::new(has_short),
                })
            }
        } else { None };

        let ke = c.n_expert_used.max(1);
        let df_ff = c.dflash.as_ref().map_or(0, |d| d.n_ff);
        let df_q = c.dflash.as_ref().map_or(0, |d| d.n_head * d.head_dim);
        let ff = (ke * c.n_ff_exp).max(c.n_ff).max(df_ff);
        let att_dim = (c.n_head * c.head_dim).max(df_q);
        let mut sizes = vec![
            ("h", c.n_embd), ("hq", c.n_embd * 9 / 32), ("mix", c.n_embd), ("qkv", channels), ("z", c.ssm_d_inner), ("beta", nv), ("g", nv),
            ("y", channels), ("o", c.ssm_d_inner), ("qg", c.n_head * 2 * c.head_dim), ("q", c.n_head * c.head_dim),
            ("kraw", kv), ("k", kv), ("v", kv), ("att", c.n_head * c.head_dim), ("rl", c.n_expert), ("wts", ke),
            ("ge", ff), ("ue", ff), ("ye", ke * c.n_embd), ("shg", c.n_ff_shexp), ("shu", c.n_ff_shexp),
            ("shy", c.n_embd), ("sg", 1), ("wh", ke), ("attp", c.n_head * ATT_SPLITS * (c.head_dim + 2)),
            ("ffq", ff * 9 / 32), ("shq", c.n_ff_shexp * 9 / 32), ("attq", att_dim * 9 / 32),
            ("oq", c.ssm_d_inner * 9 / 32),
        ];
        if qsa_on { sizes.extend([("ik", QSA_D), ("iq", QSA_H * QSA_D), ("iqn", QSA_H * QSA_D)]); }
        if c.hc_n > 0 {
            let d = c.hc_n * c.n_embd;
            sizes.extend([("xn", d), ("xnq", d * 9 / 32), ("lo", c.hc_rank), ("hg", d), ("inj", c.hc_n), ("mo", c.n_embd),
                          ("pk", d), ("pq", d), ("pg", d), ("pn", d), ("pv", c.n_embd), ("emb", c.n_embd)]);
        } else if c.mhc_streams > 0 {
            let d = c.mhc_streams * c.n_embd;
            sizes.extend([("mr", d), ("xn", d), ("mo", c.n_embd)]);
        }
        let mhc_ones = if c.mhc_streams > 0 {
            let d = c.mhc_streams * c.n_embd;
            let b = gpu.zeros::<f32>(d)?;
            gpu.put(&vec![1.0f32; d], &b, 0)?;
            Some(b)
        } else {
            None
        };
        let hada = match &c.hadamard {
            Some(r) => {
                // ponytail: the rotated inputs stay floats. A rotated file with int8-input expert types needs a
                // `quant_xq` of "hr" and of the rotated SwiGLU output.
                for (name, info) in &m.w.g.tensors {
                    if name.contains("_exps.") && !GgmlType::from_u32(info.ty)?.float_x() {
                        anyhow::bail!("{name}: a rotated (prism.hadamard) expert matrix of type {} runs only on the CPU", GgmlType::from_u32(info.ty)?.name());
                    }
                }
                let up = |n: usize| -> anyhow::Result<Buf> { let b = gpu.zeros::<f32>(n)?; gpu.put(r.signs(n), &b, 0)?; Ok(b) };
                if r.dense {
                    // A dense file rotates the inputs of its mixer and FFN matrices; the attention and ssm_out inputs go
                    // through "hr" at their own width: n_embd (signs 0) or one other width for both (signs 2; Ternary
                    // Bonsai 2.5 27B: 6144 against an n_embd of 5120).
                    let wide: Vec<usize> = [c.n_head * c.head_dim, c.ssm_d_inner].into_iter().filter(|&w| w != 0 && w != c.n_embd).collect();
                    anyhow::ensure!(wide.iter().all(|&w| w == wide[0]),
                        "a rotated (prism.hadamard) dense file runs on the GPU with at most one attention and ssm_out width besides n_embd");
                    let w = wide.first().copied().unwrap_or(c.n_embd);
                    sizes.push(("hr", w.max(c.n_embd)));
                    Some([up(c.n_embd)?, up(c.n_ff)?, up(w)?])
                } else {
                    sizes.push(("hr", c.n_embd));
                    Some([up(c.n_embd)?, up(c.n_ff_exp)?, up(c.n_embd)?]) // signs 2 unused: no attention rotation
                }
            }
            None => None,
        };
        let mut bufs = sizes.into_iter().map(|(name, n)| Ok((name, gpu.zeros::<f32>(row_cap * n)?))).collect::<anyhow::Result<HashMap<_, _>>>()?;
        // The value-head order the ssm_out of a dense rotated file reads (`config::Hadamard::ssm_out_perm`).
        if let Some(perm) = c.hadamard.as_ref().filter(|r| r.dense).and_then(|r| r.ssm_out_perm(c.ssm_d_inner, c.ssm_n_group, c.ssm_dt_rank)) {
            let b = gpu.zeros::<u32>(perm.len())?;
            gpu.put(&perm, &b, 0)?;
            bufs.insert("hperm", b);
        }
        let (x, logits, ids) = (gpu.zeros::<f32>(row_cap * hcn * c.n_embd)?, gpu.zeros::<f32>(row_cap * c.n_vocab)?, gpu.zeros::<i32>(row_cap * ke)?);
        let amax = gpu.zeros::<i32>(row_cap)?;
        let slots = gpu.zeros::<i32>(row_cap * ke)?;
        let step_rope = gpu.zeros::<i32>(4 * row_cap)?;
        let step_buf = Buf::new(step_rope.addr(), 4 * row_cap * 4, step_rope.clone());
        let rope_buf = Buf::new(step_rope.addr() + 8 * row_cap as u64, 8 * row_cap, step_rope);
        let gpu_mrope = gpu.zeros::<i32>(8)?;
        let pf_min = chunk.min(ctx);
        let pf_slab_rest = prefill::Scratch::slab_bytes(m, pf_min);
        let auto_cap = auto.map_or(ctx, |(_, cap)| if cap == 0 { ctx } else { cap.min(ctx) });
        let pf_extras = prefill::Scratch::extra_bytes(m, auto_cap.min(ctx));
        // Under an enforced margin the arena leaves room on top of it for the buffers made after it (a margin above
        // `att_reserve` used to hide them there, and the check after the load then halved the chunk): the QSA scratch
        // (`QsaBufs`: `sel` and `mask` are `qsa_reserve`, plus `score` and each slot's `ring` and `saved`), the int8
        // activation scratch the first prompt grows at the largest chunk (`lazy_scratch`, two buffers) and the prefill
        // buffers outside the slab (`pf_extras`, up to six). Each rounds up to a 2 MiB granule on HIP; on the other
        // backends that over-reserves a few MB.
        let draft_reserve = m.draft_model.as_deref().map_or(0, |dm| {
            let d = &dm.cfg;
            let nattn = d.layers.iter().filter(|&&k| k == LayerKind::Attn).count();
            let dense: usize = dm.w.g.tensors.values().filter(|t| !t.name.contains("exps"))
                .map(|t| dm.w.g.bytes(t).len()).sum();
            dense + 2 * nattn * ctx * d.n_head_kv * d.head_dim * 2 + prefill::Scratch::bytes_for(dm, 4096.min(ctx))
        });
        let free_before_arena = (&*gpu).mem_info()?.0;
        let exact_reserve = *AUTO_RESERVE_EXACT;
        let reserve_for = |rows: usize| -> usize {
            let qsa_reserve = if qsa_on {
                4 * rows * (c.idx_top_k + QSA_POOL + 1) + 4 * rows * (ctx / QSA_POOL + 1).div_ceil(32)
            } else { 0 };
            let ple_reserve = if c.n_embd_ple > 0 { 8 * rows * c.n_embd } else { 0 };
            let att_reserve = 2 * ctx * c.n_head_kv * c.head_dim * 2 + (768 << 20) + qsa_reserve + (384 << 20) + (384 << 20) + ple_reserve;
            let post_arena = if floor_on {
                let (qsa, qsa_bufs) = if qsa_on {
                    (qsa_reserve + 4 * QSA_ROWS.max(row_cap) * (ctx / QSA_POOL) + 2 * ns * 4 * c.n_layer * QSA_RING, 3 + 2 * ns)
                } else { (0, 0) };
                qsa + lazy_scratch(c, if exact_reserve { rows } else { auto_cap }) + ((qsa_bufs + 2 + 6) << 21) + ple_reserve
            } else { 0 };
            (vram_margin + post_arena).max(1536 << 20).max(att_reserve)
        };
        let fit_arena = |held: usize| -> (usize, usize) {
            let arena = if auto.is_some() && c.is_moe() && m.loras.is_empty() {
                free_before_arena.saturating_sub(held).saturating_sub(pf_extras).saturating_sub(draft_reserve)
            } else { 0 };
            let max = match auto {
                Some(_) if arena > pf_slab_rest + (64 << 20) => {
                    prefill::Scratch::fit_chunk(m, arena - pf_slab_rest, pf_min, auto_cap.max(pf_min))
                }
                _ => pf_min,
            };
            (arena, max)
        };
        let mut qsa_rows = if exact_reserve { pf_min.next_multiple_of(64) } else { auto_cap.max(pf_min).next_multiple_of(64) };
        let mut held = reserve_for(qsa_rows);
        if exact_reserve {
            for _ in 0..4 {
                let (_, fit) = fit_arena(held);
                let next = fit.next_multiple_of(64);
                if next <= qsa_rows { break; }
                qsa_rows = next;
                held = reserve_for(qsa_rows);
            }
        }
        let (arena_bytes, pf_max) = fit_arena(held);
        // Hyper-connection prefill scratch is ~4x larger a token, so a large chunk leaves fewer expert slots: qwen4exp at
        // 943 tokens (warm) prefills 447 tok/s with 1024, 347 with 4096. Long prompts gain (each chunk restages the experts
        // not resident: Flash-Next at 4764 tokens 132 -> 158 tok/s on a 3060), so `calibrate` picks per machine.
        // Routed-expert LoRA factors go to the device before the expert budget is taken. The old path (host deltas in
        // `apply_lora_gpu_down`, no graphs, no chunked prefill) stays where the backend has no `lora_rows` (Vulkan) or
        // the experts read rotated inputs.
        let has_exp_lora = m.loras.iter().flat_map(|l| l.entries.keys()).any(|n| n.ends_with(".ffn_down_exps.weight"));
        let lora_host = !m.loras.is_empty() && (!gpu.has_lora_rows() || c.hadamard.is_some());
        let mut lora_down: HashMap<usize, Vec<LoraDown>> = HashMap::new();
        let mut lora_tmp = None;
        if has_exp_lora && !lora_host {
            let up = |v: &[Vec<f32>]| -> anyhow::Result<Buf> { let f = v.concat(); let b = gpu.zeros::<f32>(f.len())?; gpu.put(&f, &b, 0)?; Ok(b) };
            let mut rank = 0;
            for l in &m.loras {
                for (name, e) in &l.entries {
                    let Some(il) = name.strip_prefix("blk.").and_then(|r| r.strip_suffix(".ffn_down_exps.weight")).and_then(|i| i.parse::<usize>().ok()) else { continue };
                    // The part's layers and the MTP block after them.
                    if il < range.start || il > range.end { continue; }
                    let mult = if l.alpha > 0.0 { l.scale * l.alpha / e.rank as f32 } else { l.scale };
                    lora_down.entry(il).or_default().push(LoraDown { mult, rank: e.rank, nexp: e.n_expert, a: up(&e.a)?, b: up(&e.b)? });
                    rank = rank.max(e.rank);
                }
            }
            if rank > 0 { lora_tmp = Some(gpu.zeros::<f32>(row_cap.max(chunk.min(ctx)) * ke * rank)?); }
        }
        let mut pf_arena: Option<Buf> = None;
        let mut arena_cache = None;
        if auto.is_some() && arena_bytes <= pf_slab_rest + (64 << 20) {
            crate::say!("--chunk dynamic: the {} MB left after the margin and the attention buffers hold no arena with a prefill buffer; this load runs a fixed chunk", arena_bytes >> 20);
        }
        let want = prefill::Scratch::slab_bytes(m, pf_max).saturating_sub(pf_slab_rest);
        let ram = crate::memory::available_ram().unwrap_or(0) as usize;
        let share = (crate::memory::total_ram().unwrap_or(0) / 4) as usize;
        let evict = want.min(ram.saturating_sub(2 << 30)).min(share);
        if want > 0 && evict == 0 && arena_bytes > pf_slab_rest + (64 << 20) {
            crate::say!("--chunk dynamic: no RAM to park the experts a prompt's buffer pushes out, so this load runs a fixed chunk");
        }
        if arena_bytes > pf_slab_rest + (64 << 20) && !(want > 0 && evict == 0) {
            match gpu.zeros::<u8>(arena_bytes) {
                Ok(a) => match ExpertCache::new_in(m, &*gpu, 0, vram_margin, range.start..range.end + (mtp && c.eagle3.is_none()) as usize, Some((&a, ((a.addr() + a.len() as u64 - pf_slab_rest as u64) & !15).saturating_sub(a.addr()) as usize))) {
                    Ok(mut c) => {
                        c.uncap();
                        if evict > 0 && evict < want {
                            crate::say!("--chunk dynamic: {} MB of RAM for the experts the prefill buffer pushes out ({} needed; past it a long prompt reads them from the model)", evict >> 20, want >> 20);
                        }
                        let kept = want > 0 && evict > 0 && c.keep_evicted(&*gpu, evict);
                        if want > 0 && !kept {
                            crate::say!("--chunk dynamic: no RAM to park the experts a prompt's buffer pushes out, so this load runs a fixed chunk");
                        } else {
                            if std::env::var_os("STRATA_EXPERT_MB").is_some() {
                                crate::say!("--chunk dynamic: STRATA_EXPERT_MB is not used, the arena sizes the expert pools");
                            }
                            crate::say!("--chunk dynamic: arena {} MB of VRAM (expert pool {} MB; {} MB kept outside it for the attention buffers of a deep pass), {}; VRAM {} MB free",
                                a.len() >> 20, c.slot_bytes_total() >> 20, held >> 20,
                                if kept { format!("host cache {} MB of RAM reserved", evict >> 20) }
                                else { "no room to grow the buffer, so no host cache".to_string() },
                                (&*gpu).mem_info()?.0 >> 20);
                            arena_cache = Some(c);
                            pf_arena = Some(a);
                        }
                    }
                    Err(e) => crate::say!("--chunk dynamic: {e:#}; the prefill buffer gets its own VRAM"),
                },
                Err(e) => crate::say!("--chunk dynamic: no single {} MB block for the expert arena ({e:#}); the prefill buffer gets its own VRAM", arena_bytes >> 20),
            }
        }
        // Wave 3 (B1): exact-sequential models never touch the chunked prefill
        // slab on the default path, so don't allocate it before the expert
        // budget is measured (~498 MiB ≈ 105 slots at chunk 1024). `pf_set`
        // allocates lazily (shrinking the cache) if chunked prefill is ever
        // forced (STRATA_FORCE_CHUNKED_PREFILL clears this prediction).
        let exact_seq_slab_skip = pf_arena.is_none() && auto.is_none()
            && std::env::var_os("STRATA_FORCE_CHUNKED_PREFILL").is_none_or(|v| v == "0")
            && (m.w.g.klsb().is_some() || crate::model::canonical_bf16_asked())
            && !prefill::chunk_covered_arch(m, &layers);
        let pf = if chunk > 0 && !lora_host && !exact_seq_slab_skip {
            match &pf_arena {
                Some(a) => {
                    let base = (a.addr() + a.len() as u64 - pf_slab_rest as u64) & !15;
                    let view = Buf::new(base, (a.addr() + a.len() as u64 - base) as usize, a.clone());
                    Some(prefill::Scratch::with_slab(m, &*gpu, pf_min, view)?)
                }
                None => {
                    let big = if auto.is_some() { pf_min.max(4096.min(ctx)) } else { pf_min };
                    match prefill::Scratch::new(m, &*gpu, big) {
                        Ok(s) => Some(s),
                        Err(e) if big != pf_min => {
                            crate::say!("prefill buffer: {e:#}; the chunk stays {pf_min}");
                            Some(prefill::Scratch::new(m, &*gpu, pf_min)?)
                        }
                        Err(e) => return Err(e).context("prefill buffer"),
                    }
                }
            }
        } else { None };
        let pf_rows = if auto.is_some() && pf_arena.is_some() { pf_max } else { pf.as_ref().map_or(0, |p| p.chunk) };
        let qsa = if qsa_on {
            let (top, nbs) = (c.idx_top_k / QSA_POOL, ctx / QSA_POOL);
            let (sst, mw) = (1 + c.idx_top_k + QSA_POOL, (nbs + 1).div_ceil(32));
            let rows = pf_rows.next_multiple_of(64);
            // Decode reads cell-list rows 0 .. row_cap; a prefill chunk (STRATA_QSA_GATHER) writes one row a token, so the
            let sel_rows = row_cap.max(pf_rows);
            let per = |_| gpu.zeros::<f32>(c.n_layer * QSA_RING);
            Some(QsaBufs { ring: (0..ns).map(per).collect::<anyhow::Result<_>>()?, saved: (0..ns).map(per).collect::<anyhow::Result<_>>()?, score: gpu.zeros::<f32>(QSA_ROWS.max(row_cap) * nbs)?,
                           sel: gpu.zeros::<i32>(sel_rows * sst)?, mask: gpu.zeros::<u32>((rows * mw).max(1))?, top, nbs, sst, mw })
        } else { None };
        // Each slot's `save_state` copy, before the expert plan so that it leaves room for them (one slot allocates it
        // at its first `save_state`).
        let mut seqs: Vec<Seq> = (0..ns).map(|_| Seq { ple_prev: [-1, -1], saved_ple_prev: [-1, -1], ple_undo: ([-1, -1], vec![]), ..Default::default() }).collect();
        if ns > 1 { for q in &mut seqs { q.saved = alloc_saved(&*gpu, &layers, true)?; } }
        let saved = std::mem::take(&mut seqs[0].saved);
        // `step_batch` covers plain dense attention models in one part; the rest decode `STEP_ROWS` rows a forward.
        // A model with DeltaNet layers or experts takes the layers of the prefill (`prefill_chunk` in rows mode), also
        // over the parts of a --device split.
        let dense = layers.iter().all(|l| matches!(l.mixer, Mixer::Attn { .. }) && matches!(l.ffn, Ffn::Dense { .. }));
        let one = range.start == 0 && last;
        let plain = (one || !dense) && (!last || output_norm.is_some() && output.is_some()) && !mtp && c.hc_n == 0 && c.n_embd_ple == 0 && !qsa_on
            && c.hadamard.is_none() && layers.iter().enumerate().all(|(il, l)| l.attn_norm.is_some() && l.post_norm.is_some() && l.mhc.is_none() && l.ple.is_none()
                && c.rope_layer.get(range.start + il).copied().unwrap_or(true));
        let bt = match &pf {
            // MiniCPM5 interleaves independent slots without a shared row forward for prefill or decode.
            Some(p) if ns > STEP_ROWS && plain && gpu.kv_rows() && c.arch != "minicpm5_moe" => {
                // ponytail: 128 rows a forward, the size of the CUDA argmax scratch; split the argmax to go past it.
                let cap = ns.min(pf_rows).min(128);
                let rows = pf_rows;
                Some(Batch { dense, cap, rows, step: gpu.zeros::<i32>(2 * rows)?, kvt: gpu.zeros::<u64>(layers.len() * 2 * rows)?, logits: gpu.zeros::<f32>(if last { cap * c.n_vocab } else { 1 })?,
                             amax: gpu.zeros::<i32>(cap)?, attp: gpu.zeros::<f32>(cap * c.n_head * ATT_SPLITS * (c.head_dim + 2))? })
            }
            _ => None,
        };
        let mut ext_draft = if k > 0 && last && ns == 1 && m.draft_model.is_some() {
            let dm = m.draft_model.as_deref().unwrap();
            let d_gpu = gpu.share()?;
            let dchunk = if auto.is_some() { 4096.min(ctx) } else { chunk };
            let mut dg = match Self::load_part(dm, d_gpu, ctx, dchunk, vram_margin, 0, 0..dm.cfg.n_layer, 1, None, draft_pool, false) {
                Ok(g) => g,
                Err(e) if auto.is_some() && dchunk != chunk => {
                    crate::say!("draft model: {e:#}; loading it again with a {chunk} token chunk");
                    Self::load_part(dm, gpu.share()?, ctx, chunk, vram_margin, 0, 0..dm.cfg.n_layer, 1, None, draft_pool, false)?
                }
                Err(e) => return Err(e),
            };
            dg.graph_tag = 1u64 << 62;
            if dg.saved.is_empty() {
                dg.saved = alloc_saved(&*dg.gpu, &dg.layers, false)?;
            }
            Some(Box::new(dg))
        } else {
            None
        };
        // STRATA_KV_HOST: one layer's cache-sized VRAM buffer pair. Prefill copies a host layer's cache prefix into it
        // (a DMA copy, ~10x what the attention kernel reads from mapped memory) and runs the usual kernel on it.
        let kv_stage = match layers.iter().enumerate().filter(|(il, _)| *il < c.n_layer && crate::host_attn::on_host(*il))
            .filter_map(|(_, l)| match &l.mixer { Mixer::Attn { kc, .. } => kc.first().map(|b| b.len()), _ => None }).max() {
            Some(b) if std::env::var_os("STRATA_HA_NO_STAGE").is_none() => match (gpu.alloc(b), gpu.alloc(b)) {
                (Ok(k), Ok(v)) => Some((k, v)),
                _ => { crate::say!("host KV: no VRAM for the {} MB prefill staging, prefill reads the cache over PCIe", 2 * b >> 20); None }
            },
            _ => None,
        };
        // Pinned/UVA PLE hot-row cache backend hook and fixed/double PLE input buffers (allocated outside any graph
        // capture). The pinned cache is configured even when side-stream staging is disabled so prefetch hints can
        // populate pinned tiles; `STRATA_PLE_GPU_OFFLOAD=0` keeps the legacy synchronous `put_embed` upload path.
        let ple_offload = if ple_ring.is_some() { gpu.ple_offload()? } else { None };
        if let Some(off) = &ple_offload { m.configure_ple_offload(off.clone()); }
        let ple_gpu = match ple_offload.as_ref() {
            Some(off) if ple_ring.is_some() && std::env::var("STRATA_PLE_GPU_OFFLOAD").map_or(true, |v| v != "0") => {
                let one_part = range.start == 0 && last;
                let mut slots = vec![bufs["emb"].clone()];
                if one_part { slots.push(gpu.zeros::<f32>(row_cap * c.n_embd)?); }
                let pf_slots = match &pf {
                    Some(p) if p.chunk > 0 => {
                        let cap = pf_max.max(p.chunk);
                        vec![gpu.zeros::<f32>(cap * c.n_embd)?, gpu.zeros::<f32>(cap * c.n_embd)?]
                    }
                    _ => Vec::new(),
                };
                let stage = off.alloc_pinned((row_cap * c.n_embd).saturating_mul(4).max(4)).ok().flatten();
                Some(PleGpu { offload: off.clone(), slots, active: 0, next_slot: 0, pf_slots, pf_active: 0, pf_next: 0, stage })
            }
            _ => None,
        };
        if ple_ring.is_some() && std::env::var_os("STRATA_PLE_STATS").is_some() {
            crate::say!("{}", m.ple_pin_summary());
        }
        let (free1, _) = gpu.mem_info()?;
        // Past the budget the driver spills buffers to system memory: RADV then runs a long prefill slowly enough to
        // hit amdgpu's job timeout and lose the device. The check now holds the whole margin, as the backend's `alloc`
        // floor does: a cap at 512 MB here let a run start below the margin it was asked to keep free.
        // Without a `--vram-margin` on the command line only the first 512 MB are checked, as before the floor.
        let floor = if floor_on { vram_margin } else if crate::backend::margin_floor() { 0 } else { vram_margin.min(512 << 20) };
        ensure!(free1 >= floor, "the model, KV cache and prefill scratch leave {} MB of VRAM free, under the {} MB \
            margin: lower --ctx or --parallel, use --kv q8 or a smaller --chunk (--vram-margin 0 skips this check)", free1 >> 20, floor >> 20);

        // The post-fit reserve's non-overhead terms, kept for the trim after the pools exist.
        let (mut fit_lazy, mut fit_kv_peak, mut fit_pf_lazy, mut fit_slack) = (0usize, 0usize, 0usize, 0usize);
        let mut cache = if let Some(c) = arena_cache {
            Some(c)
        } else if c.is_moe() {
            // STRATA_EXPERT_MB sets the expert slot budget explicitly (0: no slots, every expert on the CPU, which the
            // split test relies on); otherwise use free VRAM minus margin.
            let budget = match std::env::var("STRATA_EXPERT_MB")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
            {
                Some(mb) => {
                    crate::say!("note: STRATA_EXPERT_MB={mb} override active (reported free device heap: {} MB)", free1 >> 20);
                    mb << 20
                }
                // The buffers that follow the slots have no budget: without their room the slots end at the margin
                // and the check below refuses by a few MB (Qwen3.6 on HIP at 512 MB, once the dense weights stopped
                // leaving rounding slack). `after_pools` counts the ones that are known; the backend also grows some
                // scratch lazily after the slots (the int8 activation buffer of `q8_x`, which `lazy_scratch` sizes from the chunk
                // and the widest GEMM input), and the floor refuses it when the slots took free minus margin to the byte.
                // On Windows WDDM, `--vram-margin` triggers strict `VK_EXT_memory_budget` floor checks against
                // reclaimable `dwm.exe` memory, while omitting it leaves `floor_on = false` so `ExpertCache` can pack
                // VRAM to 0 MiB free and OOM on the first runtime scratch allocation (or spill weights to PCIe RAM).
                // Reserve `lazy_scratch + slack` on Windows (default 64 MiB; override via `STRATA_WDDM_SLACK_MB`),
                // leaving Linux/macOS behavior unchanged when `STRATA_WDDM_SLACK_MB` is unset.
                None => {
                    let wddm_reserve = cfg!(target_os = "windows") || std::env::var_os("STRATA_WDDM_SLACK_MB").is_some();
                    let slack = std::env::var("STRATA_WDDM_SLACK_MB")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(if cfg!(target_os = "windows") { 64 } else { 0 }) << 20;
                    let reserve_on = floor_on || wddm_reserve;
                    let eff_rows = match &pf {
                        Some(p) => p.chunk,
                        None if lora_host || exact_seq_slab_skip || chunk == 0 => 0,
                        None => pf_min,
                    };
                    let lazy = if reserve_on { lazy_scratch(c, eff_rows) } else { 0 };
                    let pf_lazy = if reserve_on && pf.is_none() && eff_rows > 0 {
                        prefill::Scratch::bytes_for(m, eff_rows)
                    } else { 0 };
                    let kv_peak = if reserve_on && grow {
                        let kv_bytes = |pos: usize| (gpu.kv_words(pos * kv, c.head_dim) + gpu.kv_words_v(pos * kv, c.head_dim)).saturating_mul(2);
                        let attn = range.clone().zip(&layers).filter(|(il, ly)| matches!(ly.mixer, Mixer::Attn { .. }) && !crate::host_attn::on_host(*il)).count();
                        ns.saturating_mul(attn).saturating_mul(kv_bytes(ctx).saturating_sub(kv_bytes(kv0)))
                    } else { 0 };
                    let slack = slack.max(if floor_on { PROMPT_CACHE_VRAM_SLACK } else { 0 });
                    fit_lazy = lazy;
                    fit_kv_peak = kv_peak;
                    fit_pf_lazy = pf_lazy;
                    fit_slack = slack;
                    let overhead = if reserve_on { POOL_FILL_OVERHEAD } else { 0 };
                    let reserve = post_fit_reserve(lazy, kv_peak, pf_lazy, slack, overhead);
                    free1.saturating_sub(vram_margin + reserve).saturating_sub(after_pools(&*gpu, m))
                }
            };
            Some(ExpertCache::new(m, &*gpu, pool_override.unwrap_or_else(|| budget.saturating_sub(draft_pool.unwrap_or(0))), vram_margin, range.start..range.end + (mtp && c.eagle3.is_none()) as usize)?)
        } else { None };
        // Eager loads (multi-part / RPC, where the lanes run on the head part but verifies execute across
        // parts) allocated their snapshot buffers with the layers above; lazy loads defer them to the first
        // non-empty draft (`ensure_snap`), funded by whatever VRAM is then free plus pool eviction, so
        // speculation costs no pool slots until it is actually used.
        let nsnap = if snap_eager { snap_wanted } else { 0 };
        let (snap_fixed_bytes, snap_per_state_bytes) = if snap_wanted > 0 {
            let stride = gpu.delta_snap_stride().max(1);
            let n_delta = layers.iter().filter(|l| matches!(l.mixer, Mixer::Delta { .. })).count();
            (n_delta * TMAX * (channels + 2 * nv) * 4,
             n_delta * (c.ssm_conv.saturating_sub(1) * channels * 4 + (c.ssm_d_inner * dk + stride - 1) / stride * 4))
        } else { (0, 0) };
        // STRATA_MLOCK_EXPERTS has locked the experts' pages already; registering them with the device (`pin_host`)
        // lets a prompt's staging copies DMA from the mapped file instead of a host copy through the pinned ring, which
        // held the copies under the link's rate. Qwen3.8-Flash-Next UD-IQ4_XS: 57.6 GB in 7 s at load (HIP).
        // Not when the model exceeds RAM: `weights::cold` drops each staged run's pages there, under the device.
        // A backend whose registration copies the pages (`pin_cold_only`: CUDA on cards without read-only
        // registration) takes only the layers with experts outside the slots, the only ones that ever stage.
        if let Some(cache) = cache.as_ref().filter(|_| {
            crate::weights::mlock_experts_on()
                && crate::weights::fits_ram()
                && !(gpu.host_share() && !m.w.g.anon_spans().is_empty())
        }) {
            let t0 = std::time::Instant::now();
            let mut bytes = 0usize;
            let cold = |il: usize| cache.layer(il).is_some() && !(0..c.n_expert).all(|e| cache.resident(il, e));
            'pin: for il in range.clone().filter(|&il| c.is_moe_layer(il) && (!gpu.pin_cold_only() || cold(il))) {
                for name in crate::expert_cache::MATS {
                    let Ok(w) = m.w.layer(il, name) else { continue };
                    match gpu.pin_host(w.data) {
                        Ok(true) => bytes += w.data.len(),
                        Ok(false) => break 'pin,
                        Err(e) => { crate::say!("warning: registering the expert pages failed at layer {il} ({e:#}); the rest stage through the ring"); break 'pin; }
                    }
                }
            }
            if bytes > 0 { crate::say!("expert pages: registered {} MB with the device in {:.1} s (staging copies DMA from them)", bytes >> 20, t0.elapsed().as_secs_f64()); }
        }
        let moe_layers: Vec<usize> = range.clone().filter(|&il| c.is_moe_layer(il)).collect();
        let hc_cnt = if c.hc_n > 0 { Some(gpu.zeros::<u32>(HC_CNT)?) } else { None };
        let host_exp = if cache.is_some() && !moe_layers.is_empty() { HostShare::new(m, &*gpu, &moe_layers)? } else { None };
        let worker = if !moe_layers.is_empty() { Some(CpuWorker::new_with_capacity(m, &*gpu, moe_layers, row_cap)?) } else { None };
        // R3a: prefetch the next layer's experts predicted by the previous token's routing there. Disabled on gfx11xx/iGPU
        // where the small L2 cache causes prefetching to evict active lines and hurt decode throughput.
        let want_prefetch = std::env::var("STRATA_MOE_PREFETCH").is_ok_and(|v| v != "0");
        if c.is_moe() && want_prefetch && !gpu.moe_prefetch_supported() {
            crate::say!("note: STRATA_MOE_PREFETCH ignored on {} (gfx11xx/iGPU L2 cache too small for MoE expert prefetch)", gpu.device());
        }
        let prefetch = c.is_moe() && gpu.moe_prefetch_supported() && want_prefetch;
        let pids = if prefetch { Some(gpu.zeros::<i32>((c.n_layer + 1) * c.n_expert_used)?) } else { None };
        let dense_pf = match dense_prefetch_mib(&*gpu, c) {
            0 => None,
            mib => {
                let table = gpu.zeros::<u64>(2 * DENSE_PF_MAX * layers.len().max(1))?;
                let mut n = Vec::new();
                for (i, l) in layers.iter().enumerate() {
                    let r = dense_ranges(l, mib << 20);
                    let flat: Vec<u64> = r.iter().flat_map(|&(p, b)| [p, b as u64]).collect();
                    if !flat.is_empty() { gpu.put(&flat, &table, 2 * DENSE_PF_MAX * i)?; }
                    n.push(r.len());
                }
                crate::say!("dense weights: next layer's first {mib} MiB are read while the combine waits for the CPU (STRATA_DENSE_PREFETCH)");
                Some(DensePf { table, n })
            }
        };
        let mb = |b: usize| b as f64 / 1048576.0;
        if let Some((chunks, bytes)) = arena.summary() {
            crate::say!("dense weights: {chunks} arena chunks, {} MB of them used", bytes >> 20);
        }
        // The fit reserve above carries a measured pool/fill overhead allowance, but the
        // allocator's segment rounding varies with the transient pattern, so re-measure:
        // while the free VRAM after the pools and the buffers above them is under the
        // margin plus the reserve, shrink the pools by the shortfall (residency only).
        if floor_on && fit_slack > 0 {
            if let Some(cache) = cache.as_mut().filter(|cache| !cache.mapped()) {
                let target = vram_margin.saturating_add(post_fit_reserve(fit_lazy, fit_kv_peak, fit_pf_lazy, fit_slack, 0));
                for _ in 0..3 {
                    let Ok((free, _)) = gpu.mem_info() else { break };
                    if free >= target || cache.slots() == 0 { break }
                    let per_slot = (cache.slot_bytes_total() / cache.slots().max(1)).max(1);
                    let new_budget = cache.slot_bytes_total().saturating_sub(target - free + per_slot);
                    if !cache.resize(m, &*gpu, new_budget)? { break }
                    crate::say!("expert slots: trimmed to {} of {} to keep the {} MiB margin and post-fit reserve ({} MiB free)", cache.slots(), cache.full().1, vram_margin >> 20, free >> 20);
                }
            }
        }
        crate::say!(
            "GPU memory: {:.0} MB for weights and state (KV {:.0} MB for {kv0} tokens{}{}, prefill {:.0} MB){}",
            mb(free0.saturating_sub(free1)), mb((gpu.kv_words(kv0 * kv, c.head_dim) + gpu.kv_words_v(kv0 * kv, c.head_dim)) * 2 * c.layers[range.clone()].iter().filter(|&&k| k == LayerKind::Attn).count()),
            if ns > 1 { format!(" in each of {ns} slots") } else { String::new() },
            if grow { format!(", growing to {ctx} on demand") } else { String::new() }, mb(pf.as_ref().map_or(0, |p| p.bytes())),
            cache.as_ref().map_or(String::new(), |x| if x.mapped() {
                format!("; plus {} of {} experts read in place from the model file ({:.0} MB)", x.resident_count(), x.total_experts(), mb(x.mapped_bytes()))
            } else {
                format!("; plus {} of {} experts on the GPU in {:.0} MB", x.resident_count(), x.total_experts(), mb(x.slot_bytes_total()))
            }),
        );
        // R3: expert bytes per token and the per-layer working set, against the 6 MB L2 of the V100, so the prefetch
        // decision has numbers in the log (the attained GB/s is printed after a bench run).
        if let Some(ca) = &cache {
            let k = c.n_expert_used;
            let per = (0..ca.layers_len()).map(|il| ca.active_set_bytes(il, k)).max().unwrap_or(0);
            let per_slot = if ca.slots() > 0 { ca.slot_bytes_total() / ca.slots() } else { 0 };
            crate::detail!("expert traffic: {:.1} MB per layer active set (top-{k}), {:.1} MB per token over {} MoE layers, {} slots at {:.2} MB/slot{}",
                mb(per), mb(ca.token_bytes(k)), ca.total_experts() / c.n_expert.max(1), ca.slots(), per_slot as f64 / (1024.0 * 1024.0),
                if prefetch { ", next-layer L2 prefetch on (STRATA_MOE_PREFETCH)" } else { "" });
        }
        let mtp = mtp_head;
        let adapt_every = std::env::var("STRATA_ADAPT_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
        // Pass 65: the Pass 63 bounded 16-token cadence floor is REMOVED — it
        // stacked multiplicatively with the swap byte budget (16-token windows ×
        // 24 swaps = 1.5 swaps/token) and doubled the per-adapt decay half-life
        // in tokens (0.95/adapt), freezing stale residents against promotion.
        // The per-adapt byte budget in expert_cache::swap bounds fault rate by
        // itself; STRATA_ADAPT_EVERY still overrides the cadence.
        // Prompts below this many tokens go through `step` instead of batched prefill. 8 (was 32): the batched
        // path amortizes routed-expert weight reads over the whole prompt, which matters most exactly on the
        // 8..32-token prompts that measured 1.3-2.3 tok/s step-by-step (Pass 32). `STRATA_PF_SHORT` overrides.
        let short = std::env::var("STRATA_PF_SHORT").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8);
        let adapt_swaps = std::env::var("STRATA_ADAPT_SWAPS").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
        let keep_decode_set = std::env::var_os("STRATA_RESET_COUNTS").is_some();
        let pf_auto = pf.is_some().then_some(PfAuto { min: pf_min, max: pf_max }).filter(|_| auto.is_some() && pf_arena.is_some());
        let _ = &mut ext_draft;
        // Trimming empties the working set: file-backed weight pages go to standby (fine), but a
        // resident anonymous tier arena (or RAM pin arena) would have its dirty private pages
        // written to pagefile.sys and refaulted during decode — load/gen disk thrash (Pass 38).
        // Pass 65: the guard now covers ALL resident anon arenas (`arena_ram_bytes` includes
        // the tier matrix cache, which the old arena/pin-only check missed — it could spill
        // a populated matrix cache on serve reload) and skips entirely in bounded mode,
        // where the WS governor is the sole quota owner (a trim resets the quota to
        // unlimited until its next tick).
        if crate::klsb::arena_ram_bytes() == 0
            && !crate::memory::bounded_mode(crate::weights::total_mapped_bytes() + crate::klsb::packed_tier_bytes())
        {
            crate::weights::trim_working_set();
        }
        let nlay = layers.len();
        Ok(GpuModel { m, gpu, layers, output_norm, output_hc, output, ple_ring, ple_gpu, qsa, ple_prev: [-1, -1], saved_ple_prev: [-1, -1], ple_undo: ([-1, -1], vec![]), bufs, row_cap, tree_run: Default::default(), draft_lora_run: Default::default(), draft_scratch: None, tree_force_fallback: std::cell::Cell::new(false), prompt_recording: std::cell::Cell::new(false), draft_force_uncaptured: std::cell::Cell::new(false), x, worker, logits, amax, ids, slots, step_buf, rope_buf, host_emb: Vec::new(), host_step: Vec::new(), rope_offset: 0, hada, mrope: false, mrope_buf: gpu_mrope, pf_mrope: None, pf_mrope_buf: None, ctx, pos: 0, saved, saved_pos: 0, saved_ids: vec![], reply_base: vec![], reply_mark: 0, reply_kept: false, sys: None, parked: vec![], owner: 0, saved_owner: 0, sys_owner: 0, cache_ram: 0, cache, adapt_every, adapt_swaps, keep_decode_set, hits: 0, misses: 0, tokens: 0, hit_ready: 0, hit_late: 0, bus_picks: 0, argmax_device: 0, argmax_host: 0, route_snap_hits: 0, route_snap_misses: 0, last_misses: vec![0; nlay], mailbox_writes: Default::default(), mailbox_reads: Default::default(), pids, dense_pf, host_exp, hc_defer: Default::default(), hc_pend: Default::default(), hc_cnt, cpu_time: Duration::ZERO, resumed: Default::default(), lora_applied: Default::default(), lora_down, lora_tmp, lora_host, lora_host_deltas: lora_host || std::env::var_os("STRATA_LORA_HOST").is_some(), drafts: (0, 0), ngram_gate: DraftGate::default(), ext_gate: DraftGate::default(), split_time: Default::default(), k, nsnap, snap_wanted, snap_failed: false, snap_fixed_bytes, snap_per_state_bytes, short, pf, pf_auto, pf_arena, prompt_cache_path: None, prompt_cache_identity: 0, prompt_cache_vram_reserved: false, bt, mtp, dflash, ext_draft, ext_draft_pend: Vec::new(), drafts_off: None, mhc_ones, graph_tag: 0, ngram: None, first: range.start, next: None, rpc: Vec::new(), vram_margin,
                      cur: 0, seqs, kv_cap: if grow { vec![kv0; ns] } else { vec![] }, kv0,
                      kv_win: if grow { vec![0; ns] } else { vec![] }, kv_drop: if grow { vec![0; ns] } else { vec![] },
                      kv_window_on: std::env::var_os("STRATA_KV_WINDOW").is_some_and(|v| v != "0"), rows: vec![], row_keys: HashMap::new(), row_tokens: 0, rows_kvt: None,
                      // KLSB prefill CPU share defaults to 0: the GPU grouped KLSB kernel is exact, so missed
                      // experts stage on the GPU beside the resident tiles instead of reconstructing on the CPU
                      // (the old 0.5 default sent half of all misses to the CPU worker). Opt in with
                      // STRATA_KLSB_PREFILL_CPU_FRAC=<0..1> (a positive seed also re-enables the adaptive balance in
                      // prefill.rs, which never lifts a 0 seed); STRATA_KLSB_PREFILL_CPU=0 disables CPU prefill
                      // entirely. Non-KLSB models keep their 0.5 adaptive seed.
                      cpu_frac: if m.w.g.klsb().is_some() {
                          std::env::var("STRATA_KLSB_PREFILL_CPU_FRAC").ok().and_then(|v| v.trim().parse::<f64>().ok())
                              .filter(|v| v.is_finite()).map_or(0.0, |v| v.clamp(0.0, 1.0))
                      } else { 0.5 },
                      cpu_unsampled: 0, kv_stage, hand: Vec::new() })
    }

    /// Clear KV and recurrent state (and forget the `prefill_cached` prefix, whose KV this zeroes).
    pub fn reset(&mut self) -> anyhow::Result<()> {
        crate::detail!("reset: slot {} drops {} saved ids and its stash", self.cur, self.saved_ids.len());
        self.saved_ids.clear();
        self.reply_base.clear();
        self.reply_mark = 0;
        self.reply_kept = false;
        self.sys = None;
        if let Some(h) = self.mtp.as_mut() {
            h.pos = 0; h.pend.clear(); h.adapt_window = 0x0FFF; h.adapt_skip = 0;
            h.short_oob.set(0); h.use_short.set(h.short.is_some());
        }
        if let Some(df) = self.dflash.as_mut() {
            df.pos = 0;
            df.pend_ctx = 0;
            df.short_oob.set(0);
            df.use_short.set(df.short.is_some());
            df.cur_block.set(df.cfg.block_size);
            df.low_streak.set(0);
            df.gate.set(DraftGate::default());
            for dl in &df.layers {
                self.gpu.memset(&dl.kc[self.cur])?;
                self.gpu.memset(&dl.vc[self.cur])?;
            }
        }
        if let Some(ed) = self.ext_draft.as_mut() {
            ed.reset()?;
        }
        self.ext_draft_pend.clear();
        if let Some(ng) = self.ngram.as_mut() { ng.reset(); }
        // A window ends with its sequence: rows are positions again. The forwards recorded under it go.
        if self.windowed(self.cur) {
            (self.kv_win[self.cur], self.kv_drop[self.cur]) = (0, 0);
            self.gpu.graph_clear()?;
        }
        // A slot whose KV grew gives the VRAM back (its new caches are zeroed).
        let shrink = self.kv_cap.get(self.cur).is_some_and(|&n| n > self.kv0);
        if shrink { self.kv_resize(self.cur, self.kv0, false)?; }
        for l in self.layers.iter().chain(self.mtp.as_ref().map(|h| &h.layer)) {
            match &l.mixer {
                Mixer::Delta { conv, s, .. } => { self.gpu.memset(&conv[self.cur])?; self.gpu.memset(&s[self.cur])?; }
                Mixer::Attn { kc, vc, .. } if !shrink => { self.gpu.memset(&kc[self.cur])?; self.gpu.memset(&vc[self.cur])?; }
                Mixer::Attn { .. } => {}
            }
        }
        self.pos = 0;
        self.rope_offset = 0;
        self.ple_prev = [-1, -1];
        self.reset_ple_parity();
        for r in &mut self.rpc { r.send(rpc::RESET, &[])?; }
        if let Some(n) = self.next.as_mut() { n.reset()?; }
        Ok(())
    }

    pub fn has_dflash(&self) -> bool { self.tail().dflash.is_some() }
    pub fn has_ext_draft(&self) -> bool { self.tail().ext_draft.is_some() }
    /// Whether any pipeline part has an expert cache that is not fully resident in VRAM.
    pub fn has_offloaded_experts(&self) -> bool {
        self.parts().any(|p| p.cache.as_ref().is_some_and(|c| !c.fully_resident()))
    }
    /// Lower the speculative draft count uniformly across every part (never raises past the loaded cap).
    pub fn cap_k(&mut self, max_k: usize) -> usize {
        let eff = self.parts().fold(max_k, |k, p| k.min(p.k));
        let mut p = Some(self);
        while let Some(q) = p {
            q.k = eff;
            p = q.next.as_deref_mut();
        }
        eff
    }

    fn verify_gemm(&self, nt: usize) -> bool {
        // MiniCPM5 decodes one token per slot with GEMV. Its GEMM path is prefill only.
        if self.serial_decode_only() { return false; }
        let min = std::env::var("STRATA_VERIFY_GEMM").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
        min > 0 && nt >= min && self.rows.is_empty()
    }

    pub(super) fn reset_shortlist(&self) {
        let t = self.tail();
        if let Some(h) = &t.mtp {
            h.short_oob.set(0);
            h.use_short.set(h.short.is_some());
        }
        if let Some(df) = &t.dflash {
            df.short_oob.set(0);
            df.use_short.set(df.short.is_some());
            df.cur_block.set(df.cfg.block_size);
            df.low_streak.set(0);
            df.gate.set(DraftGate::default());
        }
    }

    pub(super) fn note_short_tokens(&self, tokens: &[u32]) {
        let track = |short: &Option<Shortlist>, oob_c: &std::cell::Cell<usize>, use_c: &std::cell::Cell<bool>| {
            if !use_c.get() { return; }
            let Some(sl) = short else { return };
            let mut oob = oob_c.get();
            for &tok in tokens {
                if !sl.in_set.get(tok as usize).copied().unwrap_or(false) {
                    oob += 1;
                    if oob > 4 {
                        use_c.set(false);
                        break;
                    }
                }
            }
            oob_c.set(oob);
        };
        let t = self.tail();
        if let Some(h) = &t.mtp { track(&h.short, &h.short_oob, &h.use_short); }
        if let Some(df) = &t.dflash { track(&df.short, &df.short_oob, &df.use_short); }
    }

    /// Run an image prompt as a fresh sequence and return its last logits: text tokens through `step`, image tokens
    /// through `step_embed` with their M-RoPE positions. `step` then uses the RoPE offset for text past the image.
    pub fn prefill_image(&mut self, p: &crate::vision::Prompt, embs: &[Vec<Vec<f32>>]) -> anyhow::Result<Vec<f32>> {
        Ok(self.prefill_image_with(p, embs, &[], 0, &mut |_| Ok(()))?.0)
    }

    /// `prefill_image` with `prefill_cached`'s prefix cache and `between` every 64 tokens (the other slots' decode
    /// steps, under `--parallel`; this slot is made current again after it). `hashes` name each image's source
    /// (`Prompt::cache_keys`), so a cached prefix is reused across an image only when it is the same image; the
    /// state after `keep` rows is saved for the next turn. Returns the logits and the rows reused.
    pub fn prefill_image_with(&mut self, p: &crate::vision::Prompt, embs: &[Vec<Vec<f32>>], hashes: &[u64], keep: usize,
        between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>) -> anyhow::Result<(Vec<f32>, usize)> {
        self.prefill_image_cached_with(p, embs, hashes, 0, keep, between)
    }

    /// Like `prefill_image_with`, also saving the first `sys` rows for requests with different images.
    /// The system prefix must be within `keep` and end before the first image, otherwise it is ignored.
    pub fn prefill_image_cached_with(&mut self, p: &crate::vision::Prompt, embs: &[Vec<Vec<f32>>], hashes: &[u64], sys: usize, keep: usize,
        between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>) -> anyhow::Result<(Vec<f32>, usize)> {
        ensure!(self.rpc.is_empty(), "images do not work with --rpc");
        let r = self.prefill_image_body(p, embs, hashes, sys, keep, between);
        if r.is_err() { let _ = self.pf_end(); }
        r
    }

    fn prefill_image_body(&mut self, p: &crate::vision::Prompt, embs: &[Vec<Vec<f32>>], hashes: &[u64], sys: usize, keep: usize,
        between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>) -> anyhow::Result<(Vec<f32>, usize)> {
        self.rows.clear();
        // The draft head has not seen the image rows; image prompts decode without MTP/DFlash. The drafters are set
        // aside until the next text prompt (`drafts_back`).
        let t = self.tail();
        let head = t.mtp.is_some() || t.dflash.is_some();
        if head || t.ext_draft.is_some() {
            // At the start size, the head's KV cache stays the size of the slot's while it is aside (`kv_resize`
            // changes both). The prompt starts over anyway: the saved states go below.
            if head { self.reset()?; }
            let t = self.tail_mut();
            t.drafts_off = Some((t.mtp.take(), t.dflash.take(), t.ext_draft.take()));
        }
        self.tail_mut().ext_draft_pend.clear();
        // The host copies of saved states (parked, stashed) hold the head's buffers too, so they no longer fit.
        if head {
            crate::detail!("forget_saved: an image prompt takes the drafters aside ({} parked, {} saved ids)", self.parked.len(), self.saved_ids.len());
            self.forget_saved();
        }
        // Without a hash per image the prompt is not keyed: no reuse, nothing saved.
        let keep = if hashes.len() == p.images.len() { keep.min(p.ids.len() - 1) } else { 0 };
        crate::detail!("prefill_image: {} ids, {} images, {} hashes, keep {keep}", p.ids.len(), p.images.len(), hashes.len());
        if let Err(e) = self.pf_grow(p.ids.len()) { crate::say!("prefill buffer: {e:#}; the image prompt runs in the buffer it has"); }
        let keys = p.cache_keys(hashes);
        // Stash the state at the end of the system prompt, as `prefill_cached` does for text, so the next image
        // request with the same system prompt (and a different image) resumes there instead of reading it again.
        // `sys` counts the rows before the first image, which are plain text ids, so their cache keys are the ids.
        let sys = if keep > 0 && sys <= keep && p.images.first().map_or(true, |s| s.start >= sys) { sys } else { 0 };
        let reused = self.cache_begin(&keys, keep)?;
        if sys > reused {
            self.prefill_image_range(p, embs, reused, sys, between)?;
            self.stash(&keys[..sys])?;
        }
        let from = reused.max(sys);
        if keep > from {
            self.prefill_image_range(p, embs, from, keep, between)?;
            self.save_state()?;
            (self.saved_ids, self.saved_owner) = (keys[..keep].to_vec(), self.owner);
        }
        let logits = self.prefill_image_range(p, embs, from.max(keep), p.ids.len(), between)?;
        self.rope_offset = p.next_position - self.pos as i32;
        let _resting = self.pf_end().unwrap_or_else(|e| { crate::say!("prefill buffer: {e:#}; the reply runs with the buffer it has"); false });
        if let Err(e) = self.adapt_experts() { crate::say!("prefill buffer: {e:#}; the experts stay where they are"); }
        Ok((logits, reused))
    }

    /// Take back the drafters an image prompt set aside. The states saved without the head do not fit its buffers,
    /// so they go: the prompt starts over (`cache_begin` resets the drafters with the rest). An external draft model
    /// syncs itself (`ext_draft_sync_prompt`).
    pub(super) fn drafts_back(&mut self) -> anyhow::Result<()> {
        let Some((mtp, dflash, ext)) = self.tail_mut().drafts_off.take() else { return Ok(()) };
        let head = mtp.is_some() || dflash.is_some();
        // Back to the start size first, which the head's KV cache kept.
        if head {
            crate::detail!("forget_saved: taking the drafters back after an image prompt ({} parked, {} saved ids)", self.parked.len(), self.saved_ids.len());
            self.reset()?;
            self.forget_saved();
        }
        let t = self.tail_mut();
        (t.mtp, t.dflash, t.ext_draft) = (mtp, dflash, ext);
        Ok(())
    }

    /// Drop the saved state and the stashes whose buffers an image prompt is about to change, so nothing is taken
    /// back that no longer fits (`unstash` copies by position). The parked states stay: an image prompt takes the
    /// draft head aside, which changes its own buffers, but a parked state belongs to whichever conversation parked
    /// it, and `parked_fits` skips one whose buffers do not match rather than letting `unpark` fail the request.
    fn forget_saved(&mut self) {
        self.saved_ids.clear();
        let mut p = Some(&mut *self);
        while let Some(q) = p { q.sys = None; p = q.next.as_deref_mut(); }
    }

    /// Whether `parts` fits this model's buffers for a state of `n` tokens. `unpark` enforces this before it copies
    /// anything; the selection asks it first, so a state that does not fit is skipped and left parked for a prompt
    /// whose shape does fit, instead of being chosen and failing the whole request.
    fn parts_fit(&self, parts: &[PartCopy], n: usize) -> bool {
        if parts.len() != self.parts().count() { return false }
        let mut q = self.parts();
        parts.iter().all(|c| {
            let Some(m) = q.next() else { return false };
            let (slot, kv) = (m.slot_lens(), m.kv_bufs());
            slot.len() == c.slot.len() && slot.iter().zip(&c.slot).all(|(&b, d)| b == d.len())
                && kv.len() == c.kv.len() && kv.iter().zip(&c.kv).all(|((b, r), d)| d.len() == b.len() / r * n)
        })
    }

    /// `parts_fit` for a parked state.
    fn parked_fits(&self, p: &Parked) -> bool { self.parts_fit(&p.parts, p.ids.len()) }

    /// Rows `from..to` of an image prompt, from position `from`; returns the last row's logits.
    fn prefill_image_range(&mut self, p: &crate::vision::Prompt, embs: &[Vec<Vec<f32>>], from: usize, to: usize,
        between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>) -> anyhow::Result<Vec<f32>> {
        let cur = self.cur;
        let mut logits = Vec::new();
        // Text runs go through the batched prefill: their positions follow one another, shifted by `rope_offset`.
        // Image rows go in batched forwards of up to a chunk (`prefill_image_rows`).
        type Between<'a, M> = &'a mut dyn FnMut(&mut M) -> anyhow::Result<()>;
        let text = |s: &mut Self, a: usize, b: usize, logits: &mut Vec<f32>, between: Between<Self>| -> anyhow::Result<()> {
            if a >= b { return Ok(()) }
            s.rope_offset = p.positions[a][0] - s.pos as i32;
            *logits = s.prefill_with(&p.ids[a..b], &mut |s| { between(s)?; s.use_slot(cur); Ok(()) })?;
            Ok(())
        };
        let mut i = from;
        for (span, e) in p.images.iter().zip(embs) {
            let end = span.start + span.n_tokens();
            if end <= i { continue; }
            if span.start >= to { break; }
            ensure!(e.len() == span.n_tokens(), "image at {} has {} embeddings, expected {}", span.start, e.len(), span.n_tokens());
            text(self, i, span.start.min(to), &mut logits, between)?;
            // `between` after each batched run, or after 64 rows one per forward.
            let (mut k, mut since) = (i.max(span.start) - span.start, 0);
            let stop = end.min(to) - span.start;
            while k < stop {
                if since >= 64 { between(self)?; self.use_slot(cur); since = 0; }
                let j = span.start + k;
                let n = self.prefill_image_rows(&e[k..stop], &p.positions[j..span.start + stop], &p.ids[j..span.start + stop])?;
                if n > 0 { (k, since) = (k + n, 64); continue; }
                logits = self.step_embed(&e[k], p.positions[j], p.ids[j])?;
                (k, since) = (k + 1, since + 1);
            }
            i = end.min(to);
        }
        text(self, i, to, &mut logits, between)?;
        Ok(logits)
    }

    /// `step` for an image token: `x` is its embedding (a projector row), `pos` its M-RoPE positions [t, y, x, z],
    /// `id` the placeholder token, whose PLE input the model takes as `Model::step_embed` does.
    fn step_embed(&mut self, x: &[f32], pos: [i32; 4], id: u32) -> anyhow::Result<Vec<f32>> {
        if self.pos >= self.ctx { bail!("context full ({} tokens; raise --ctx)", self.ctx); }
        self.kv_need(self.cur, self.pos + 1)?;
        ensure!(!self.windowed(self.cur), "an image token into a sliding K/V window");
        let seq = self.begin_seq();
        self.gpu.put(&x.repeat(self.m.cfg.hc_n.max(1)), &self.x, 0)?;
        if self.ple_ring.is_some() {
            self.ple_undo = (self.ple_prev, vec![id]);
            if self.ple_prefetch_on() { let _ = self.m.prefetch_ple_tokens(self.ple_prev, &[id]); }
            let pe = self.m.ple_embed(&mut self.ple_prev, id);
            self.upload_decode_ple_host(&pe)?;
        }
        self.gpu.put(&[self.pos as i32, seq as i32], &self.step_buf, 0)?;
        self.gpu.put(&pos.map(|p| [p, seq as i32]).concat(), &self.mrope_buf, 0)?;
        self.mrope = true;
        let r = self.pass(1);
        self.mrope = false;
        r?;
        let t = self.tail();
        let mut logits = t.gpu.get::<f32>(&t.logits, 0, self.m.cfg.n_vocab)?;
        if t.finish(1, gq_min(self.pos, 1), None)? { logits = t.gpu.get::<f32>(&t.logits, 0, self.m.cfg.n_vocab)?; }
        self.after_forward(1)?;
        Ok(logits)
    }

    /// Slots (`load_slots`).
    pub fn slots(&self) -> usize { self.seqs.len() }

    /// Make slot `s` current: `prefill`, `prefill_cached`, `step`, `reset` and the rest then use its state.
    pub fn use_slot(&mut self, s: usize) {
        if let Some(n) = self.next.as_mut() { n.use_slot(s); }
        if s == self.cur { return; }
        let mut q = std::mem::take(&mut self.seqs[s]);
        std::mem::swap(&mut self.pos, &mut q.pos);
        std::mem::swap(&mut self.rope_offset, &mut q.rope);
        std::mem::swap(&mut self.saved, &mut q.saved);
        std::mem::swap(&mut self.saved_pos, &mut q.saved_pos);
        std::mem::swap(&mut self.saved_ids, &mut q.saved_ids);
        std::mem::swap(&mut self.saved_owner, &mut q.saved_owner);
        std::mem::swap(&mut self.sys, &mut q.sys);
        std::mem::swap(&mut self.sys_owner, &mut q.sys_owner);
        std::mem::swap(&mut self.reply_kept, &mut q.reply_kept);
        std::mem::swap(&mut self.ple_prev, &mut q.ple_prev);
        std::mem::swap(&mut self.saved_ple_prev, &mut q.saved_ple_prev);
        std::mem::swap(&mut self.ple_undo, &mut q.ple_undo);
        self.seqs[self.cur] = q;
        self.cur = s;
    }

    /// Whether slot `s` holds an image prompt (its RoPE positions are offset from its KV rows) or a sliding K/V window
    /// (its rows are offset from its positions): `step_rows` and `step_batch` do not take it.
    pub fn slot_shifted(&self, s: usize) -> bool {
        (if s == self.cur { self.rope_offset != 0 } else { self.seqs[s].rope != 0 }) || self.windowed(s)
    }

    /// The tokens behind slot `s`'s saved state and their owner (see `prefill_cached`).
    pub fn slot_saved(&self, s: usize) -> (&[u32], u64) {
        if s == self.cur { (&self.saved_ids, self.saved_owner) } else { (&self.seqs[s].saved_ids, self.seqs[s].saved_owner) }
    }

    /// The most rows `step_batch` takes (0: this model has no batched decode).
    /// Most tokens of one `verify` forward on this backend (4 on HIP, `TMAX` on CUDA and Vulkan).
    pub fn tmax(&self) -> usize { self.gpu.verify_rows() }

    pub fn batch_cap(&self) -> usize { if self.parts().all(|p| p.bt.is_some()) { self.bt.as_ref().map_or(0, |b| b.cap) } else { 0 } }

    pub fn is_moe(&self) -> bool { self.m.cfg.is_moe() }

    /// MiniCPM5's attention path currently steps each slot separately instead of batching rows.
    pub fn serial_decode_only(&self) -> bool { self.m.cfg.arch == "minicpm5_moe" }



    /// Context size in tokens (per slot).
    pub fn ctx(&self) -> usize { self.ctx }

    fn slot_pos(&mut self, s: usize) -> &mut usize { if s == self.cur { &mut self.pos } else { &mut self.seqs[s].pos } }

    /// `kv_need` for slot `s`'s next token.
    pub fn kv_step(&mut self, s: usize) -> anyhow::Result<()> { let p = *self.slot_pos(s); self.kv_need(s, p + 1) }

    /// Make slot `s`'s attention KV hold `upto` positions, when the slots' KV grows on demand: it doubles, to at least
    /// `upto` and at most `ctx`, keeping its rows. Past `ctx` it leaves the "context full" error to the caller.
    /// Under a window (`kv_reserve`) the rows are positions past its drop.
    fn kv_need(&mut self, s: usize, upto: usize) -> anyhow::Result<()> {
        if let Some(n) = self.next.as_mut() { n.kv_need(s, upto)?; }
        let Some(&cap) = self.kv_cap.get(s) else { return Ok(()) };
        if upto > self.ctx { return Ok(()) }
        // A windowed slot asked for a shorter prompt (`prefill_slots` before `cache_begin` resets it) needs no rows.
        let rows = upto.saturating_sub(self.kv_drop[s]);
        if rows <= cap { return Ok(()) }
        self.kv_resize(s, rows.max(2 * cap).next_multiple_of(self.kv0).min(self.ctx), true)
    }

    /// Whether slot `s` keeps a sliding K/V window (`kv_reserve`).
    fn windowed(&self, s: usize) -> bool { self.kv_win.get(s).is_some_and(|&w| w > 0) }

    /// The current slot's sliding window (0: none) and the positions it dropped.
    fn kv_window(&self) -> (usize, usize) {
        (self.kv_win.get(self.cur).copied().unwrap_or(0), self.kv_drop.get(self.cur).copied().unwrap_or(0))
    }

    /// The current slot's K/V row of position `pos`.
    fn kv_row(&self, pos: usize) -> usize { pos - self.kv_drop.get(self.cur).copied().unwrap_or(0) }

    /// How many positions a window trails its cache's cap: the most one forward writes (a prefill chunk or a verify)
    /// plus the `KV_DROP_STEP` its rows are dropped in steps of, so the window of a forward's first query and all its
    /// tokens fit.
    fn kv_slack(&self) -> usize {
        (self.pf_rows_max().max(self.tmax()) + KV_DROP_STEP).next_multiple_of(KV_DROP_STEP)
    }

    /// `kv_need` for the current slot's positions up to `upto` (a forward's, or a whole prompt's), falling back to a
    /// sliding window when the card has no VRAM for the growth: the slot grows as far as it can (`KV_LADDER` smaller
    /// sizes), keeps its rows, and its attention from then on sees the last `cap - kv_slack()` positions; `kv_room`
    /// drops the rows before that as the sequence passes them. The window stays until `reset`. Only a one-part model
    /// windows, only with `STRATA_KV_WINDOW=1`, and only when the failed growth left every layer as it was; any other
    /// failure stays an error.
    fn kv_reserve(&mut self, upto: usize) -> anyhow::Result<()> {
        let s = self.cur;
        if self.windowed(s) { return Ok(()) }
        let e = match self.kv_need(s, upto) { Ok(()) => return Ok(()), Err(e) => e };
        if !e.is::<KvNoRoom>() || self.next.is_some() || !self.rpc.is_empty() { return Err(e) }
        // The window drops the first positions, BOS and the system prompt with them: only when asked for.
        if !self.kv_window_on { return Err(e) }
        // Vulkan's QSA kernels have no window offset: a sparse-attention model there keeps the out-of-VRAM error.
        if self.qsa.is_some() && self.gpu.name() == "vulkan" { return Err(e) }
        // The MTP head's layer has a cache of the same rows that `kv_shift` does not move: it keeps the error too.
        if self.mtp.is_some() { return Err(e) }
        let mut size = (upto - self.kv_drop[s]).max(2 * self.kv_cap[s]).next_multiple_of(self.kv0).min(self.ctx);
        for _ in 0..KV_LADDER {
            let cap = self.kv_cap[s];
            size = (cap + (size - cap) / 2).next_multiple_of(self.kv0);
            if size <= cap { break }
            match self.kv_resize(s, size, true) {
                Ok(()) => break,
                Err(e) if e.is::<KvNoRoom>() => {}
                Err(e) => return Err(e),
            }
        }
        let (cap, slack) = (self.kv_cap[s], self.kv_slack());
        ensure!(cap >= 2 * slack, "{e:#}; {cap} positions are too few for a sliding window of the rest");
        self.kv_win[s] = cap - slack;
        crate::say!("KV window: slot {s} keeps the last {} positions in {cap} rows from position {} on; older ones are dropped ({e:#})",
                    cap - slack, self.pos);
        self.gpu.graph_clear()
    }

    /// Make room in the current slot's K/V for a forward that writes its next `nt` positions: grow it (`kv_reserve`),
    /// or under a window drop the rows before the window of the forward's first query, in steps of `KV_DROP_STEP`.
    /// Errors rather than let a forward write past the cache.
    fn kv_room(&mut self, nt: usize) -> anyhow::Result<()> {
        let (s, upto) = (self.cur, self.pos + nt);
        ensure!(self.kv_cap.is_empty() || upto <= self.ctx, "context full ({} tokens; raise --ctx)", self.ctx);
        self.kv_reserve(upto)?;
        let Some(&cap) = self.kv_cap.get(s) else { return Ok(()) };
        let (w, drop) = (self.kv_win[s], self.kv_drop[s]);
        if upto - drop <= cap { return Ok(()) }
        let to = (self.pos + 1).saturating_sub(w) / KV_DROP_STEP * KV_DROP_STEP;
        ensure!(w > 0 && to > drop && upto - to <= cap, "no K/V rows for positions {} .. {upto} (cap {cap}, window {w}, drop {drop})", self.pos);
        self.kv_shift(s, to - drop, self.pos - drop)?;
        self.kv_drop[s] = to;
        self.gpu.graph_clear()
    }

    /// Move the first `used` rows of slot `s`'s attention K/V (and the QSA pooled keys) `d` rows down, dropping the
    /// first `d`. The copies go in pieces of `d` rows from the front, so none overlaps the rows it reads.
    fn kv_shift(&self, s: usize, d: usize, used: usize) -> anyhow::Result<()> {
        let (g, cap) = (&*self.gpu, self.kv_cap[s]);
        // `b`'s first `n` units of `w` bytes, `d` units down.
        let mv = |b: &Buf, w: usize, d: usize, n: usize| -> anyhow::Result<()> {
            for i in (d..n).step_by(d) { g.dtod(b, i * w, b, (i - d) * w, d.min(n - i) * w)?; }
            Ok(())
        };
        for l in &self.layers {
            let Mixer::Attn { kc, vc, qsa, .. } = &l.mixer else { continue };
            for b in [&kc[s], &vc[s]] { mv(b, b.len() / cap, d, used)?; }
            // A pooled key per block of `QSA_POOL` rows; `d` is a multiple of it.
            // Main keeps one pooled-key buffer a slot: shift it with the slot's rows.
            if let Some(a) = qsa { mv(&a.pool[s], 4 * QSA_D, d / QSA_POOL, used.div_ceil(QSA_POOL))?; }
        }
        Ok(())
    }

    /// Give slot `s` attention KV caches of `new` positions (zeroed; `keep`: with the old caches' rows), the MTP
    /// head's too: it is allocated at the same start size (#150). Either all of them change or, out of VRAM, none.
    /// The recorded graphs, which hold the old caches' addresses, go.
    fn kv_resize(&mut self, s: usize, new: usize, keep: bool) -> anyhow::Result<()> {
        #[cfg(test)]
        if keep && new > KV_FAIL_ABOVE.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(KvNoRoom(format!("no VRAM to grow a slot's KV cache to {new} positions (test)")).into());
        }
        let (g, cap) = (&*self.gpu, self.kv_cap[s]);
        let grow = |this: &Self| -> anyhow::Result<Vec<Buf>> {
            let mut fresh = vec![];
            for l in this.layers.iter().chain(this.mtp.as_ref().map(|h| &h.layer)) {
                if let Mixer::Attn { kc, vc, .. } = &l.mixer {
                    for b in [&kc[s], &vc[s]] {
                        fresh.push(g.alloc(kv_replacement_bytes(b.len(), cap, new)).map_err(|e| KvNoRoom(format!(
                            "no VRAM to grow a slot's KV cache to {new} positions (lower --parallel or --ctx): {e:#}")))?);
                    }
                }
            }
            Ok(fresh)
        };
        // Peak additional memory while both sets of buffers are live.
        let need: usize = self.layers.iter().chain(self.mtp.as_ref().map(|h| &h.layer)).filter_map(|l| match &l.mixer {
            Mixer::Attn { kc, vc, .. } => Some([&kc[s], &vc[s]].into_iter().map(|b| kv_replacement_bytes(b.len(), cap, new)).sum::<usize>()),
            _ => None,
        }).sum();
        let mut fresh = match grow(self) {
            Ok(f) => f,
            Err(e) if self.cache.is_some() && e.is::<KvNoRoom>() => {
                // Reclaim enough expert slots for the full retry, including the configured margin.
                let short = g.mem_info().map_or(need, |(free, total)| {
                    let margin = if crate::backend::margin_floor() && self.vram_margin < total { self.vram_margin } else { 0 };
                    kv_growth_shrink(need, free, margin)
                });
                let cache = self.cache.as_mut().unwrap();
                let budget = cache.slot_bytes_total().saturating_sub(short);
                if cache.resize(self.m, g, budget)? { g.graph_clear()?; }
                grow(self)?
            }
            Err(e) => return Err(e),
        };
        g.sync()?;
        let mut fresh = fresh.drain(..);
        for l in self.layers.iter_mut().chain(self.mtp.as_mut().map(|h| &mut h.layer)) {
            if let Mixer::Attn { kc, vc, .. } = &mut l.mixer {
                for b in [&mut kc[s], &mut vc[s]] {
                    let nb = fresh.next().unwrap();
                    if keep { g.dtod(b, 0, &nb, 0, b.len().min(nb.len()))?; }
                    *b = nb;
                }
            }
        }
        self.kv_cap[s] = new;
        g.sync()?;
        g.graph_clear()
    }

    /// Positions the current slot's attention KV holds.
    fn kv_rows(&self) -> usize { self.kv_cap.get(self.cur).copied().unwrap_or(self.ctx) }

    /// One decode step for each of up to `STEP_ROWS` distinct slots in one forward (each weight read once): `rows` holds
    /// (slot, token, whether to return its logits). Returns per row the greedy next token (argmax, first on ties) and
    /// the logits if asked (else empty: greedy rows copy back only the token). Each forward is graphed by its slots
    /// and attention regimes, so keep the rows in slot order.
    pub fn step_rows(&mut self, rows: &[(usize, u32, bool)]) -> anyhow::Result<Vec<(u32, Vec<f32>)>> {
        let (nt, nvoc) = (rows.len(), self.m.cfg.n_vocab);
        ensure!((1..=step_rows_max()).contains(&nt) && self.mtp.is_none(), "step_rows: {nt} rows");
        ensure!(rows.iter().all(|r| !self.windowed(r.0)), "step_rows: a slot with a sliding K/V window");
        // Exact modes (Pass 58): batched forwards do not bit-match per-slot steps; decode
        // each row through the step tree on its own slot instead.
        if self.exact_batched_sequential() {
            // Greedy rows that do not return logits take the device argmax (`step_greedy`:
            // no full-vocab dtoh sync), exactly as the main greedy decode does; rows that
            // want logits keep the full readback. `STRATA_GREEDY_HOST=1` forces the host path.
            let host_argmax = std::env::var_os("STRATA_GREEDY_HOST").is_some_and(|v| v != "0");
            let mut out = Vec::with_capacity(rows.len());
            for &(s, tok, want) in rows {
                self.use_slot(s);
                if want || host_argmax {
                    let logits = self.step(tok)?;
                    let next = crate::ops::argmax(&logits) as u32;
                    if !want { self.argmax_host += 1; }
                    out.push((next, if want { logits } else { Vec::new() }));
                } else {
                    out.push((self.step_greedy(tok)?, Vec::new()));
                }
            }
            return Ok(out);
        }
        let pos: Vec<usize> = rows.iter().map(|&(s, ..)| *self.slot_pos(s)).collect();
        if pos.iter().any(|&p| p >= self.ctx) { bail!("context full ({} tokens; raise --ctx)", self.ctx); }
        for (&(s, ..), &p) in rows.iter().zip(&pos) { self.kv_need(s, p + 1)?; }
        let hc = self.m.cfg.hc_n.max(1);
        let ne = self.m.cfg.n_embd;
        self.host_emb.clear();
        self.host_emb.resize(nt * hc * ne, 0.0);
        for (i, &(_, tok, _)) in rows.iter().enumerate() {
            let base = i * hc * ne;
            self.m.embed_into(tok, &mut self.host_emb[base..base + ne]);
            for h in 1..hc {
                let (head, tail) = self.host_emb.split_at_mut(base + h * ne);
                let src = &head[base..base + ne];
                tail[..ne].copy_from_slice(src);
            }
        }
        self.gpu.put(&self.host_emb, &self.x, 0)?;
        if self.ple_ring.is_some() {
            // Each row's PLE n-gram context is its own slot's (`put_embed` used the current slot's).
            let prefetch = self.ple_prefetch_on();
            let pe: Vec<f32> = rows.iter().flat_map(|&(s, t, _)| {
                let prev = if s == self.cur { &mut self.ple_prev } else { &mut self.seqs[s].ple_prev };
                if prefetch { let _ = self.m.prefetch_ple_tokens(*prev, &[t]); }
                self.m.ple_embed(prev, t)
            }).collect();
            self.upload_decode_ple_host(&pe)?;
        }
        self.decode_entry_hook();
        let res = self.rows_pass(rows, &pos).and_then(|_| {
            let t = self.tail();
            let g = &t.gpu;
            g.argmax_rows(t.logits.addr(), nvoc, nt, t.amax.addr())?;
            let mut am = g.get::<i32>(&t.amax, 0, nt)?;
            if t.finish(nt, 0, None)? {
                g.argmax_rows(t.logits.addr(), nvoc, nt, t.amax.addr())?;
                am = g.get::<i32>(&t.amax, 0, nt)?;
            }
            rows.iter().zip(am).enumerate()
                .map(|(r, (&(.., want), t_))| Ok((t_ as u32, if want { g.get::<f32>(&t.logits, r * nvoc, nvoc)? } else { vec![] }))).collect()
        });
        let every = self.adapt_every;
        let swaps = self.adapt_swaps;
        let reset = self.keep_decode_set;
        let mut p = Some(&mut *self);
        while let Some(q) = p {
            q.rows.clear();
            if res.is_ok() {
                for &(s, ..) in rows { *q.slot_pos(s) += 1; }
                q.row_tokens += nt;
                q.adapt_every = every;
                q.adapt_swaps = swaps;
                q.keep_decode_set = reset;
                q.after_experts(nt, q.row_tokens)?;
            }
            p = q.next.as_deref_mut();
        }
        res
    }

    /// The forward of `step_rows` (input in `x`) through this part and the parts after it, as `pass`. Each forward
    /// is graphed by its slots and attention regimes; the last part's is left running.
    fn rows_pass(&mut self, rows: &[(usize, u32, bool)], pos: &[usize]) -> anyhow::Result<()> {
        let nt = rows.len();
        let seq = self.begin_seq();
        let roff = self.rope_offset;
        self.fill_steps_rope(nt, seq, |i| pos[i] as i32, |i| pos[i] as i32 + roff);
        self.flush_steps_rope()?;
        // Grouped exact attention's per-slot K/V table (`rows_kvt`): one put a forward, before the graph
        // captures or replays, mirroring the step-buffer put above. Layer i, row r: `[kc[slot], vc[slot]]`.
        if self.rows_kvt.is_none() {
            let n = (self.layers.len() * 2 * self.row_cap).max(1);
            self.rows_kvt = Some(self.gpu.zeros::<u64>(n)?);
        }
        {
            let mut table = vec![0u64; self.layers.len() * 2 * self.row_cap];
            for (i, ly) in self.layers.iter().enumerate() {
                let Mixer::Attn { kc, vc, .. } = &ly.mixer else { continue; };
                for (r, &(sl, _, _)) in rows.iter().enumerate() {
                    table[(i * self.row_cap + r) * 2..][..2].copy_from_slice(&[kc[sl].addr(), vc[sl].addr()]);
                }
            }
            let b = self.rows_kvt.as_ref().unwrap();
            self.gpu.put(&table, b, 0)?;
        }
        self.rows = rows.iter().zip(pos).map(|(r, &p)| (r.0, p)).collect();
        let id: Vec<_> = self.rows.iter().map(|&(sl, p)| (sl, gq_min(p, 1) == 0)).collect();
        let n = self.row_keys.len() as u64;
        let key = 1 << 63 | *self.row_keys.entry(id).or_insert(n) | self.ple_graph_parity();
        if !self.lora_host { self.gpu.graph(key, &mut || self.forward(nt, 0, None))?; } else { self.forward(nt, 0, None)?; }
        self.mark_decode_ple_read()?;
        if self.next.is_none() { return Ok(()); }
        self.gpu.sync()?;
        self.finish(nt, 0, None)?;
        // As in `pass`: every hyper-connection stream of the residual, and the PLE input.
        let c = &self.m.cfg;
        let xs = self.gpu.get::<f32>(&self.x, 0, nt * c.hc_n.max(1) * c.n_embd)?;
        let pe = if self.ple_ring.is_some() { self.gpu.get::<f32>(self.ple_input_buf(), 0, nt * c.n_embd)? } else { vec![] };
        let nx = self.next.as_deref_mut().unwrap();
        nx.gpu.put(&xs, &nx.x, 0)?;
        if !pe.is_empty() { nx.gpu.put(&pe, nx.ple_input_buf(), 0)?; }
        nx.rows_pass(rows, pos)
    }

    /// This part and the parts after it.
    /// Layers per part: the split of the layers over the devices.
    pub fn part_layers(&self) -> Vec<usize> { self.parts().map(|p| p.layers.len()).collect() }
    pub fn parts(&self) -> impl Iterator<Item = &GpuModel<'a>> { std::iter::successors(Some(self), |p| p.next.as_deref()) }

    /// `POST /v1/vram`: resize each part's expert cache so that `reserve` bytes of its device stay free, counting
    /// every program's use (`None`: the `--vram-margin` the part loaded with), between one slot a pool and the size
    /// it loaded with. An expert that loses its slot runs on the CPU, so answers go on, slower; growing back takes the
    /// hottest experts by the routing counts. A mapped part (`STRATA_MAP_EXPERTS`) has no slots to resize: it reports
    /// its experts and leaves the device alone. After an error here the model should be loaded again.
    pub fn vram_reserve(&mut self, reserve: Option<usize>) -> anyhow::Result<serde_json::Value> {
        let (mut slots, mut full_slots, mut bytes, mut full_bytes, mut free_min) = (0, 0, 0, 0, usize::MAX);
        let mut mapped = false;
        let mut devices = Vec::new();
        let mut part = Some(self);
        while let Some(g) = part {
            if let Some(cache) = g.cache.as_mut() {
                let keep = reserve.unwrap_or(g.vram_margin);
                if g.pf_arena.is_none() {
                    g.gpu.sync_freed()?;
                    let before = cache.slot_bytes_total();
                    let want = (before + g.gpu.mem_info()?.0).saturating_sub(keep);
                    if cache.resize(g.m, &*g.gpu, want)? {
                        g.gpu.graph_clear()?;
                        g.gpu.sync_freed()?;
                        crate::say!("vram: expert cache {} -> {} MB ({} of {} slots), {} MB of VRAM free",
                            before >> 20, cache.slot_bytes_total() >> 20, cache.slots(), cache.full().1, g.gpu.mem_info()?.0 >> 20);
                    }
                }
                mapped |= cache.mapped();
                let free = g.gpu.mem_info()?.0;
                devices.push(serde_json::json!({"reserve_mib": keep >> 20, "expert_slots": cache.slots(),
                    "expert_cache_mib": cache.slot_bytes_total() >> 20, "expert_mapped_mib": cache.mapped_bytes() >> 20,
                    "vram_free_mib": free >> 20}));
                (slots, full_slots) = (slots + cache.slots(), full_slots + cache.full().1);
                (bytes, full_bytes) = (bytes + cache.slot_bytes_total(), full_bytes + cache.full().0);
                free_min = free_min.min(free);
            }
            part = g.next.as_deref_mut();
        }
        anyhow::ensure!(!devices.is_empty(), "this model has no expert cache to resize");
        if mapped {
            crate::say!("vram: the experts are read in place (STRATA_MAP_EXPERTS), so there are no slots to resize; only the still-free device memory is reported");
        }
        Ok(serde_json::json!({"status": "ok", "reserve_mib": reserve.map(|r| r >> 20), "mapped": mapped, "expert_slots": slots,
            "expert_slots_full": full_slots, "expert_cache_mib": bytes >> 20, "expert_cache_full_mib": full_bytes >> 20,
            "vram_free_mib": free_min >> 20, "devices": devices}))
    }

    pub fn pf_chunk_bounds(&self) -> Option<(usize, usize)> { self.pf_auto.map(|a| (a.min, a.max)) }
    pub fn pf_chunk(&self) -> usize { self.pf.as_ref().map_or(0, |p| p.chunk) }
    pub(super) fn pf_chunk_min(&self) -> usize {
        let (mut min, mut all) = (usize::MAX, true);
        let mut part = Some(self);
        while let Some(q) = part {
            match q.pf.as_ref() { Some(p) => min = min.min(p.chunk), None => all = false }
            part = q.next.as_deref();
        }
        if !all || min == usize::MAX { 0 } else { min }
    }

    pub(super) fn pf_missing(&self) -> bool {
        let mut part = Some(self);
        while let Some(q) = part {
            if q.pf.is_none() { return true }
            part = q.next.as_deref();
        }
        false
    }
    pub(super) fn pf_rows_max(&self) -> usize {
        self.pf_auto.map_or_else(|| self.pf.as_ref().map_or(0, |p| p.chunk), |a| a.max)
    }

    /// Whether a load of `m` can hold the dynamic arena. `--parallel` above 1, a LoRA, a multi-stream model, the
    /// mapped experts and the growing KV cache keep a fixed chunk instead, and only those loads run at a chunk other
    /// than the resting one.
    pub fn arena_possible(m: &Model, ns: usize) -> bool {
        let c = &m.cfg;
        c.is_moe() && c.mhc_streams == 0 && ns == 1 && m.loras.is_empty()
            && !crate::expert_cache::map_wanted(m)
            && !std::env::var_os("STRATA_KV_GROW_MOE").is_some_and(|v| v != "0")
    }

    fn pf_set(&mut self, chunk: usize) -> anyhow::Result<bool> {
        let mut applied = true;
        let mut part = Some(self);
        while let Some(q) = part {
            if q.pf.as_ref().map(|p| p.chunk) == Some(chunk) { part = q.next.as_deref_mut(); continue; }
            let t0 = std::time::Instant::now();
            q.gpu.sync()?;
            if let (Some(arena), Some(cache)) = (q.pf_arena.as_ref(), q.cache.as_mut()) {
                let end = arena.addr() + arena.len() as u64;
                let limit = end.saturating_sub(prefill::Scratch::slab_bytes(q.m, chunk) as u64) & !15;
                let (pools_end, moved) = match cache.fit_below(&*q.gpu, limit) {
                    Ok(v) => v,
                    Err(e) => { let _ = q.gpu.graph_clear(); return Err(e) }
                };
                if moved { q.gpu.graph_clear()?; }
                debug_assert_eq!(pools_end % 16, 0, "pool slots are 16-byte strides from a 256-byte-aligned arena");
                let want = prefill::Scratch::slab_bytes(q.m, chunk);
                let avail = (end - pools_end) as usize;
                let floor = prefill::Scratch::slab_bytes(q.m, q.pf_auto.map_or(chunk, |a| a.min));
                if avail < floor {
                    return Err(anyhow::anyhow!("prefill buffer: the arena's free end holds {} MB, the resting buffer needs {} MB",
                        avail >> 20, floor >> 20));
                }
                let chunk = if avail < want {
                    let min = q.pf_auto.map_or(chunk, |a| a.min);
                    let fit = prefill::Scratch::fit_chunk(q.m, avail, min, chunk);
                    crate::say!("prefill buffer: {chunk} tokens needs {} MB, the host cache's free slots cover {} MB; using {fit} tokens", want >> 20, avail >> 20);
                    fit
                } else { chunk };
                let need = prefill::Scratch::slab_bytes(q.m, chunk);
                let base = end.saturating_sub(need as u64) & !15;
                let prev = q.pf.take().map(|old| old.chunk);
                q.gpu.sync_freed()?;
                let scratch = match pools_end <= base {
                    true => prefill::Scratch::with_slab(q.m, &*q.gpu, chunk, Buf::new(base, (end - base) as usize, arena.clone())),
                    false => Err(anyhow::anyhow!("prefill buffer: {chunk} tokens needs {} MB, the arena's free end holds {} MB", need >> 20, avail >> 20)),
                };
                let (scratch, built) = match scratch {
                    Ok(s) => (s, true),
                    Err(e) => match prev {
                        None => return Err(e).with_context(|| format!("prefill buffer of {chunk} tokens")),
                        Some(old) => {
                            let want = prefill::Scratch::slab_bytes(q.m, old);
                            let (pools_end, moved) = match cache.fit_below(&*q.gpu, end.saturating_sub(want as u64) & !15) {
                                Ok(v) => v,
                                Err(e2) => { let _ = q.gpu.graph_clear(); return Err(e2) }
                            };
                            if moved { q.gpu.graph_clear()?; }
                            let avail = (end - pools_end) as usize;
                            let min = q.pf_auto.map_or(old, |a| a.min);
                            let old = if avail >= want { old } else { prefill::Scratch::fit_chunk(q.m, avail, min, old) };
                            let want = prefill::Scratch::slab_bytes(q.m, old);
                            let base = end.saturating_sub(want as u64) & !15;
                            if pools_end > base {
                                return Err(e).with_context(|| format!("prefill buffer of {old} tokens: the pools cover the slab"));
                            }
                            match prefill::Scratch::with_slab(q.m, &*q.gpu, old, Buf::new(base, (end - base) as usize, arena.clone())) {
                                Ok(s) => { crate::say!("prefill buffer: {e:#}; back to the {old} token buffer"); (s, false) }
                                Err(e2) => return Err(e2).with_context(|| format!("prefill buffer of {old} tokens")),
                            }
                        }
                    }
                };
                applied &= built;
                q.pf = Some(scratch);
                q.gpu.graph_clear()?;
                if built {
                    crate::say!("prefill buffer: {chunk} tokens, {} MB at {:#x}; expert slots {}; VRAM {} MB free ({:.0} ms)",
                        need >> 20, base, cache.slots(), q.gpu.mem_info()?.0 >> 20,
                        t0.elapsed().as_secs_f64() * 1e3);
                }
                part = q.next.as_deref_mut();
                continue;
            }
            q.gpu.sync_freed()?;
            let prev = q.pf.take().map(|p| p.chunk);
            q.gpu.sync_freed()?;
            let slots0 = q.cache.as_ref().map_or(0, |c| c.slots());
            let before = q.cache.as_ref().map_or(0, |c| c.slot_bytes_total());
            let mut budget = (before + q.gpu.mem_info()?.0).saturating_sub(q.vram_margin).saturating_sub(prefill::Scratch::bytes_for(q.m, chunk));
            let mut scratch = None;
            let mut err = None;
            for attempt in 0..2 {
                if let Some(cache) = q.cache.as_mut() {
                    if cache.resize(q.m, &*q.gpu, budget)? { q.gpu.graph_clear()?; }
                }
                q.gpu.sync_freed()?;
                match prefill::Scratch::new(q.m, &*q.gpu, chunk) {
                    Ok(s) => { scratch = Some(s); break }
                    Err(e) if attempt == 0 && q.cache.is_some() => {
                        crate::say!("prefill buffer of {chunk} tokens: {e:#}; giving the expert cache {} MB back to try again", budget / 4 >> 20);
                        budget -= budget / 4;
                    }
                    Err(e) => { err = Some(e); break }
                }
            }
            let Some(s) = scratch else {
                let e = err.unwrap_or_else(|| anyhow::anyhow!("prefill buffer of {chunk} tokens: no VRAM left after four tries"));
                if let Some(old) = prev {
                    if let Ok(s) = prefill::Scratch::new(q.m, &*q.gpu, old) {
                        crate::say!("prefill buffer: {e:#}; back to the {old} token buffer");
                        q.pf = Some(s);
                        applied = false;
                        part = q.next.as_deref_mut();
                        continue;
                    }
                }
                return Err(e).with_context(|| format!("prefill buffer of {chunk} tokens"));
            };
            q.pf = Some(s);
            q.gpu.graph_clear()?;
            crate::say!("prefill buffer: {chunk} tokens, {} MB; expert slots {slots0} -> {}; {} MB of VRAM free ({:.0} ms)",
                prefill::Scratch::bytes_for(q.m, chunk) >> 20, q.cache.as_ref().map_or(0, |c| c.slots()),
                q.gpu.mem_info()?.0 >> 20, t0.elapsed().as_secs_f64() * 1e3);
            part = q.next.as_deref_mut();
        }
        Ok(applied)
    }

    pub(super) fn pf_grow(&mut self, tokens: usize) -> anyhow::Result<()> {
        let Some((min, max)) = self.pf_chunk_bounds() else { return Ok(()) };
        if self.pf_missing() || tokens <= self.pf_chunk_min() { return Ok(()) }
        let max = max.max(1);
        let passes = tokens.div_ceil(max).max(1);
        let want = tokens.div_ceil(passes).next_multiple_of(256).min(max);
        let mut cand = want.max(min);
        loop {
            match self.pf_set(cand) {
                Ok(true) => return Ok(()),
                Ok(false) if cand > min => {
                    let next = ((cand / 2) / 256 * 256).max(min);
                    if next >= cand { return Ok(()) }
                    crate::say!("prefill buffer: {cand} tokens did not fit, trying {next}");
                    cand = next;
                }
                Ok(false) => return Ok(()),
                Err(e) if cand > min => {
                    let next = ((cand / 2) / 256 * 256).max(min);
                    if next >= cand { return Err(e) }
                    crate::say!("prefill buffer: {e:#}; trying {next} tokens");
                    cand = next;
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Give the VRAM the prompt's buffer took back to the pools. True when that happened, i.e. when there are slots
    /// for `adapt_experts` to place into; the pools already had them when the chunk never left the resting size.
    pub fn pf_end(&mut self) -> anyhow::Result<bool> {
        let Some((min, _)) = self.pf_chunk_bounds() else { return Ok(false) };
        let mut big = false;
        let mut part = Some(&*self);
        while let Some(q) = part {
            if q.pf.as_ref().map_or(true, |p| p.chunk > min) { big = true; }
            part = q.next.as_deref();
        }
        if !big { return Ok(false) }
        let applied = self.pf_set(min)?;
        if !applied {
            crate::say!("prefill buffer: the {} token buffer does not fit back; the pools stay as they are", min);
        }
        Ok(applied)
    }

    /// Temporarily shrink GPU 0's expert cache so at least `need` bytes of VRAM are free while `f` runs (e.g.
    /// vision encoding when `--vram-margin 0` left GPU 0 full), then grow the cache back to its previous budget.
    pub fn with_vram_room<T>(&mut self, need: usize, f: impl FnOnce() -> anyhow::Result<T>) -> anyhow::Result<T> {
        let Some(cache) = self.cache.as_mut().filter(|_| need > 0) else { return f(); };
        self.gpu.sync_freed()?;
        let free = self.gpu.mem_info()?.0;
        if free >= need { return f(); }
        let prev_budget = cache.slot_bytes_total();
        let want = (prev_budget + free).saturating_sub(need);
        if !cache.resize(self.m, &*self.gpu, want)? { return f(); }
        let ready = self.gpu.graph_clear().and_then(|_| self.gpu.sync_freed());
        after_cache_shrink(ready, f, || {
            let cur_budget = cache.slot_bytes_total();
            self.gpu.sync_freed()?;
            let target = (cur_budget + self.gpu.mem_info()?.0)
                .saturating_sub(self.vram_margin)
                .min(prev_budget);
            let resized = match cache.resize(self.m, &*self.gpu, target) {
                Ok(changed) => changed,
                Err(e) => {
                    // Target growth failed (e.g. VRAM taken elsewhere); recover the smaller valid pool size
                    // (or 1-slot floor) so the cache is never left with empty pools.
                    cache.resize(self.m, &*self.gpu, cur_budget)
                        .or_else(|_| cache.resize(self.m, &*self.gpu, 0))
                        .map_err(|r| anyhow::anyhow!("restoring expert cache failed ({r:#}) after {e:#}"))?;
                    true
                }
            };
            if resized {
                self.gpu.graph_clear()?;
                self.gpu.sync_freed()?;
            }
            Ok(())
        })
    }

    /// Number of prefix rows `prefill_image_with` would reuse from the saved, stashed or parked states for `tokens`
    /// and `keep`, without mutating any state. Lets callers skip encoding images whose rows are already cached.
    ///
    /// A lower bound, never an over-estimate: `image_reuse_keys` asks nothing of a prompt with the draft head
    /// present, and a windowed slot's rows are not positions, so both report nothing here while `cache_begin` (which
    /// takes the head aside, and resets a window) may still find a state. Encoding an image this misses is wasteful,
    /// skipping one it claims is not: the fit predicate below is the same one `cache_begin` selects with.
    pub fn cached_image_prefix(&self, tokens: &[u32], keep: usize) -> usize {
        let t = self.tail();
        let keys = image_reuse_keys(tokens, keep, t.mtp.is_some() || t.dflash.is_some());
        // As `cache_begin`: a slot whose K/V slid starts over.
        if keys.is_empty() || self.windowed(self.cur) { return 0; }
        let (hit, own) = (self.saved_ids.len(), self.owner);
        let stashed = self.sys.as_ref().filter(|_| self.sys_owner == own)
            .map_or(0, |s| if keys.starts_with(&s.3) { s.3.len() } else { 0 });
        let extends = hit > 0 && hit >= stashed && self.saved_owner == own && keys.starts_with(&self.saved_ids);
        let best = self.parked.iter().filter(|p| p.owner == own && keys.starts_with(&p.ids) && self.parked_fits(p))
            .map(|p| p.ids.len()).max()
            .filter(|&n| n > stashed && !(extends && n <= hit));
        if let Some(n) = best { n } else if extends { hit } else { stashed }
    }

    /// The part that computes the logits.
    fn tail(&self) -> &GpuModel<'a> { self.parts().last().unwrap() }
    /// `tail`, which also holds the MTP draft head.
    fn tail_mut(&mut self) -> &mut GpuModel<'a> {
        let mut p = self;
        while p.next.is_some() { p = p.next.as_deref_mut().unwrap(); }
        p
    }

    /// Run the forward of `nt` tokens (input in `x`, per-token values in `step_buf`) through this part and the
    /// parts after it. The last part's forward is left running, as `run` leaves it.
    fn pass(&mut self, nt: usize) -> anyhow::Result<()> {
        let t0 = std::time::Instant::now();
        self.run(nt)?;
        self.mark_decode_ple_read()?;
        if self.next.is_none() { return Ok(()); }
        self.gpu.sync()?;
        let t1 = std::time::Instant::now();
        self.finish(nt, gq_min(self.pos, nt), None)?;
        let c = &self.m.cfg;
        let xs = self.gpu.get::<f32>(&self.x, 0, nt * c.hc_n.max(1) * c.n_embd)?;
        let pe = if self.ple_ring.is_some() { self.gpu.get::<f32>(self.ple_input_buf(), 0, nt * c.n_embd)? } else { vec![] };
        let nx = self.next.as_deref_mut().unwrap();
        nx.gpu.put(&xs, &nx.x, 0)?;
        if !pe.is_empty() { nx.gpu.put(&pe, nx.ple_input_buf(), 0)?; }
        let seq = nx.begin_seq();
        let steps: Vec<i32> = (0..nt).flat_map(|t| [(nx.pos + t) as i32, seq as i32]).collect();
        nx.gpu.put(&steps, &nx.step_buf, 0)?;
        nx.rope_offset = self.rope_offset;
        nx.mrope = self.mrope;
        if self.mrope { nx.gpu.put(&self.gpu.get::<i32>(&self.mrope_buf, 0, 8)?, &nx.mrope_buf, 0)?; }
        nx.gpu.put(&(0..nt).flat_map(|t| [(nx.pos + t) as i32 + nx.rope_offset, seq as i32]).collect::<Vec<_>>(), &nx.rope_buf, 0)?;
        self.split_time.0 += t1 - t0;
        self.split_time.1 += t1.elapsed();
        nx.pass(nt)
    }

    /// Test hook: run the SoloSpec GPU draft forward uncaptured (CUDA graph replay parity).
    #[cfg(test)]
    pub(crate) fn set_draft_uncaptured_for_test(&self, on: bool) { self.draft_force_uncaptured.set(on); }

    /// Test hook: force the legacy synchronous PLE upload path on an already loaded model.
    #[cfg(test)]
    pub(crate) fn clear_ple_offload_for_test(&mut self) {
        self.ple_gpu = None;
        self.reset_ple_parity();
    }

    /// Device buffer holding the current decode/verify PLE input (`"emb"` alias or the active double-buffer slot).
    fn ple_input_buf(&self) -> &Buf {
        match &self.ple_gpu {
            Some(pg) => &pg.slots[pg.active],
            None => &self.bufs["emb"],
        }
    }

    fn ple_input_addr(&self) -> u64 {
        match &self.ple_gpu {
            Some(pg) => pg.slots[pg.active].addr(),
            None => self.bufs.get("emb").map_or(0, Buf::addr),
        }
    }

    /// Parity bit for decode/verify graph keys when the PLE input is double buffered; 0 for single-slot/split paths.
    fn ple_graph_parity(&self) -> u64 {
        match &self.ple_gpu {
            Some(pg) if pg.slots.len() > 1 => (pg.active as u64) << 53,
            _ => 0,
        }
    }

    /// Upload host-computed PLE input for a decode/verify forward into the active fixed device slot through the
    /// offload side stream (waiting on the main stream before the forward reads it), or keep the legacy synchronous
    /// `put` on backends without the hook. The fixed slots are allocated at load, outside graph capture.
    fn upload_decode_ple_host(&mut self, pe: &[f32]) -> anyhow::Result<()> {
        let Some(pg) = self.ple_gpu.as_mut() else {
            return self.gpu.put(pe, &self.bufs["emb"], 0);
        };
        let n = pg.slots.len().max(1);
        let idx = pg.next_slot % n;
        pg.next_slot = (idx + 1) % n;
        pg.active = idx;
        let (offload, dst, evslot) = (pg.offload.clone(), pg.slots[idx].clone(), idx % PLE_DECODE_SLOTS);
        anyhow::ensure!(pe.len().saturating_mul(4) <= dst.len(), "decode PLE input {} values exceeds {}-byte slot", pe.len(), dst.len());
        let bytes = unsafe { std::slice::from_raw_parts(pe.as_ptr().cast::<u8>(), std::mem::size_of_val(pe)) };
        let capturing = self.gpu.capturing();
        if let Some(stage) = pg.stage.as_mut() {
            if bytes.len() <= stage.len() {
                stage.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
                if !capturing && offload.copy_pinned_to_slot(stage.as_ref(), 0, bytes.len(), &dst, 0, evslot)? {
                    offload.wait_slot(evslot)?;
                    return Ok(());
                }
            }
        }
        if !capturing && offload.copy_host_to_slot(bytes, &dst, 0, evslot)? {
            offload.wait_slot(evslot)?;
            return Ok(());
        }
        self.gpu.put(pe, &dst, 0)
    }

    /// Queue a direct pinned/UVA row gather into the next fixed PLE input slot on the side stream, waiting on the
    /// main queue before the forward graph reads it. Returns false when the backend cannot gather or we are inside
    /// graph capture (caller falls back to the exact host value upload path).
    fn upload_decode_ple_gather(&mut self, plan: &crate::model::PlePinnedGather) -> anyhow::Result<bool> {
        if self.gpu.capturing() { return Ok(false); }
        let Some(pg) = self.ple_gpu.as_mut() else { return Ok(false); };
        let n = pg.slots.len().max(1);
        let idx = pg.next_slot % n;
        let evslot = idx % PLE_DECODE_SLOTS;
        let (offload, dst) = (pg.offload.clone(), pg.slots[idx].clone());
        let bytes = plan.offsets.len().saturating_mul(plan.row_bytes);
        if bytes == 0 || bytes > dst.len() { return Ok(false); }
        if !offload.gather_pinned_to_slot(plan.slab_addr, &plan.offsets, plan.row_bytes, &dst, 0, evslot)? {
            return Ok(false);
        }
        offload.wait_slot(evslot)?;
        pg.next_slot = (idx + 1) % n;
        pg.active = idx;
        Ok(true)
    }

    /// Record the main-stream consumer point for the active decode/verify PLE slot after its forward is enqueued.
    fn mark_decode_ple_read(&self) -> anyhow::Result<()> {
        if let Some(pg) = &self.ple_gpu {
            pg.offload.mark_slot_read(pg.active % PLE_DECODE_SLOTS)?;
        }
        Ok(())
    }

    fn reset_ple_parity(&mut self) {
        if let Some(pg) = &mut self.ple_gpu {
            pg.active = 0;
            pg.next_slot = 0;
            pg.pf_active = 0;
            pg.pf_next = 0;
        }
    }

    /// Pick the next fixed prefill PLE input slot and its event slot (None: keep the legacy slab upload path).
    fn ple_prepare_prefill(&mut self) -> Option<(Buf, usize)> {
        let pg = self.ple_gpu.as_mut()?;
        if pg.pf_slots.is_empty() { return None; }
        let n = pg.pf_slots.len();
        let idx = pg.pf_next % n;
        pg.pf_next = (idx + 1) % n;
        pg.pf_active = idx;
        Some((pg.pf_slots[idx].clone(), PLE_PREFILL_EVENT_BASE + (idx & 1)))
    }

    /// Upload host PLE input into a prefill slot on the side stream; returns true when a later `wait_slot` is needed.
    fn ple_prefill_upload(&mut self, slot: &Buf, evslot: usize, pe: &[f32]) -> anyhow::Result<bool> {
        let Some(pg) = self.ple_gpu.as_ref() else { return Ok(false) };
        anyhow::ensure!(pe.len().saturating_mul(4) <= slot.len(), "prefill PLE input {} values exceeds {}-byte slot", pe.len(), slot.len());
        let bytes = unsafe { std::slice::from_raw_parts(pe.as_ptr().cast::<u8>(), std::mem::size_of_val(pe)) };
        if !self.gpu.capturing() && pg.offload.copy_host_to_slot(bytes, slot, 0, evslot)? { return Ok(true); }
        self.gpu.put(pe, slot, 0)?;
        Ok(false)
    }

    fn ple_wait_prefill(&self, evslot: usize) -> anyhow::Result<()> {
        if let Some(pg) = &self.ple_gpu { pg.offload.wait_slot(evslot)?; }
        Ok(())
    }

    fn ple_mark_prefill_read(&self, evslot: usize) -> anyhow::Result<()> {
        if let Some(pg) = &self.ple_gpu { pg.offload.mark_slot_read(evslot)?; }
        Ok(())
    }

    /// Put the embeddings of `tokens` into `x` (repeated per hyper-connection stream) and their PLE input into the
    /// active fixed PLE device buffer.
    fn put_embed(&mut self, tokens: &[u32]) -> anyhow::Result<()> {
        let (hc, ne) = (self.m.cfg.hc_n.max(1), self.m.cfg.n_embd);
        let n = tokens.len() * hc * ne;
        self.host_emb.clear();
        self.host_emb.resize(n, 0.0);
        let m = self.m;
        for (i, &t) in tokens.iter().enumerate() {
            let base = i * hc * ne;
            m.embed_into(t, &mut self.host_emb[base..base + ne]);
            for h in 1..hc {
                let (head, tail) = self.host_emb.split_at_mut(base + h * ne);
                let src = &head[base..base + ne];
                tail[..ne].copy_from_slice(src);
            }
        }
        for r in &mut self.rpc { r.step(self.pos, tokens.len(), &mut self.host_emb)?; }
        self.gpu.put(&self.host_emb, &self.x, 0)?;
        if self.ple_ring.is_some() {
            // Row indices for the whole chunk are hashed from token ids before the forward; the deterministic
            // prefetch hint warms the bounded host/pinned row cache before the gather/host read.
            if self.ple_prefetch_on() { let _ = self.m.prefetch_ple_sequence(self.ple_prev, tokens); }
            self.ple_undo = (self.ple_prev, tokens.to_vec());
            let (gather, pe) = self.m.ple_batch_gather(&mut self.ple_prev, tokens);
            if let Some(plan) = gather {
                if !self.upload_decode_ple_gather(&plan)? {
                    let pe = self.m.ple_values_for_rows(&plan.rows);
                    self.upload_decode_ple_host(&pe)?;
                }
            } else {
                self.upload_decode_ple_host(&pe)?;
            }
        }
        self.note_short_tokens(tokens);
        Ok(())
    }

    /// Whether deterministic PLE prefetch hints are enabled on the model (reads the public API indirectly through a
    /// bounded no-op hash when disabled is not available; callers guard by model prefetch flag via a cheap check).
    fn ple_prefetch_on(&self) -> bool {
        // `Model::prefetch_ple_*` already checks caches; avoid hashing twice when disabled by probing the flag through
        // a one-row hint? The Model field is private; call into a public accessor guarded by cache enablement.
        self.m.ple_prefetch_enabled()
    }

    /// Fill the reusable step+RoPE host buffer: `nt` pairs `[kv(i), seq]` then, at the second half, `[rope(i), seq]`.
    fn fill_steps_rope(&mut self, nt: usize, seq: u32, kv: impl Fn(usize) -> i32, rope: impl Fn(usize) -> i32) {
        let t = self.row_cap;
        self.host_step.clear();
        self.host_step.resize(4 * t, 0);
        for i in 0..nt {
            self.host_step[2 * i] = kv(i);
            self.host_step[2 * i + 1] = seq as i32;
            let o = 2 * t + 2 * i;
            self.host_step[o] = rope(i);
            self.host_step[o + 1] = seq as i32;
        }
    }

    /// Upload the filled step+RoPE buffer to the shared device allocation in one copy.
    fn flush_steps_rope(&mut self) -> anyhow::Result<()> {
        self.gpu.put(&self.host_step, &self.step_buf, 0)
    }

    /// Run one token; returns logits over the vocabulary.
    pub fn step(&mut self, token: u32) -> anyhow::Result<Vec<f32>> {
        if self.pos >= self.ctx { bail!("context full ({} tokens; raise --ctx)", self.ctx); }
        self.decode_entry_hook();
        self.kv_room(1)?;
        self.dflash_commit_ctx()?;
        let prof = std::env::var_os("STRATA_VK_PROF").is_some();
        let t0 = prof.then(std::time::Instant::now);
        let seq = self.begin_seq();
        self.put_embed(&[token])?;
        let (pos, drop, roff) = (self.pos, self.kv_drop.get(self.cur).copied().unwrap_or(0), self.rope_offset);
        self.fill_steps_rope(1, seq, |_| (pos - drop) as i32, |_| pos as i32 + roff);
        self.flush_steps_rope()?;
        let t1 = prof.then(std::time::Instant::now);
        self.pass(1)?;
        let t2 = prof.then(std::time::Instant::now);
        let t = self.tail();
        let mut logits = t.gpu.get::<f32>(&t.logits, 0, self.m.cfg.n_vocab)?;
        if t.finish(1, gq_min(self.pos, 1), None)? { logits = t.gpu.get::<f32>(&t.logits, 0, self.m.cfg.n_vocab)?; }
        let t3 = prof.then(std::time::Instant::now);
        self.after_forward(1)?;
        if let (Some(t0), Some(t1), Some(t2), Some(t3)) = (t0, t1, t2, t3) {
            let t4 = std::time::Instant::now();
            crate::say!("step_prof pos={}: embed_htod={:.1}us pass_submit={:.1}us gpu_wait_dtoh={:.1}us after_experts={:.1}us total={:.1}us",
                self.pos, (t1 - t0).as_secs_f64() * 1e6, (t2 - t1).as_secs_f64() * 1e6, (t3 - t2).as_secs_f64() * 1e6, (t4 - t3).as_secs_f64() * 1e6, (t4 - t0).as_secs_f64() * 1e6);
        }
        Ok(logits)
    }

    /// Total rows (including the root row) the backend's native tree verification forward supports. 0 on backends
    /// without tree kernels (HIP/Vulkan report 0 and reject tree verification).
    pub fn tree_capacity(&self) -> usize { self.gpu.tree_verify_rows() }

    /// Shared CPU reference model borrowed by the SoloSpec draft lane / shadow state.
    pub fn model(&self) -> &'a Model<'a> { self.m }

    /// Whether this model/backend can run the GPU-native SoloSpec draft-block forward (requires native tree kernels
    /// for block-bidirectional attention + cloned recurrent-state scan, and the CPU draft-lane architecture gate).
    pub fn solospec_gpu_draft_supported(&self) -> bool {
        self.tree_native_support().is_ok() && self.m.solospec_draft_support().is_ok()
    }

    /// Upload the bound SoloSpec draft-lane LoRA adapter once into device buffers (CUDA `lora_delta` kernels).
    /// Fails closed on a backend without `lora_delta` or malformed factor shapes.
    pub fn upload_solospec_draft_lora(&self, draft: &crate::solospec::DraftLora) -> anyhow::Result<DraftLoraGpu> {
        ensure!(self.gpu.supports_lora_delta(),
            "SoloSpec GPU draft lane: backend {} has no lora_delta kernel (CPU draft reference fallback)", self.gpu.name());
        let upload = |v: &[f32]| -> anyhow::Result<Buf> {
            let bytes = v.len().checked_mul(4).context("SoloSpec draft LoRA factor size overflow")?;
            let b = self.gpu.alloc(bytes.max(4))?;
            if bytes > 0 {
                let raw = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), bytes) };
                self.gpu.htod(raw, &b, 0)?;
            }
            Ok(b)
        };
        let mut factors = Vec::with_capacity(draft.factors.len());
        for f in &draft.factors {
            ensure!(f.rank > 0 && f.in_dim > 0 && f.out_dim > 0 && f.scale.is_finite(),
                "SoloSpec draft LoRA: invalid factor layer {} module {}", f.layer, f.gguf_module);
            ensure!(f.a.len() == f.rank * f.in_dim && f.b.len() == f.out_dim * f.rank,
                "SoloSpec draft LoRA: malformed factor buffers for layer {} module {}", f.layer, f.gguf_module);
            factors.push(DraftLoraDevFactor {
                layer: f.layer, module: f.gguf_module.clone(), rank: f.rank, in_dim: f.in_dim,
                out_dim: f.out_dim, scale: f.scale, a: upload(&f.a)?, b: upload(&f.b)?,
            });
        }
        Ok(DraftLoraGpu { factors })
    }

    fn ensure_draft_scratch(&mut self, nt: usize) -> anyhow::Result<()> {
        let mut conv_bytes = 0usize;
        let mut s_bytes = 0usize;
        for l in &self.layers {
            if let Mixer::Delta { conv, s, .. } = &l.mixer {
                conv_bytes = conv_bytes.max(conv[self.cur].len());
                s_bytes = s_bytes.max(s[self.cur].len());
            }
        }
        let slots = nt + 1;
        if let Some(d) = &self.draft_scratch {
            if d.slots >= slots && d.conv_bytes == conv_bytes && d.s_bytes == s_bytes { return Ok(()); }
            // The captured draft graph holds addresses of the old scratch buffers: drop recorded graphs first.
            self.gpu.graph_clear()?;
        }
        let alloc = |bytes: usize| -> anyhow::Result<Buf> { self.gpu.zeros::<f32>(bytes.div_ceil(4).max(1)) };
        let (conv_stack, conv_work, s_stack, s_work) = if conv_bytes > 0 || s_bytes > 0 {
            (Some(alloc(slots * conv_bytes.max(4))?), Some(alloc(conv_bytes.max(4))?),
             Some(alloc(slots * s_bytes.max(4))?), Some(alloc(s_bytes.max(4))?))
        } else { (None, None, None, None) };
        self.draft_scratch = Some(DraftScratch {
            slots, conv_bytes, s_bytes,
            depths: self.gpu.zeros::<i32>(64)?,
            order: self.gpu.zeros::<i32>(64)?,
            masks: self.gpu.zeros::<u64>(64)?,
            eos: self.gpu.zeros::<i32>(64)?,
            topk_part: self.gpu.zeros::<i32>(64 * 32 * 32 * 2)?,
            topk_ids: self.gpu.zeros::<i32>(64 * 32)?,
            topk_lp: self.gpu.zeros::<f32>(64 * 32)?,
            topk_lse: self.gpu.zeros::<f32>(64)?,
            conv_stack, conv_work, s_stack, s_work,
        });
        Ok(())
    }

    fn solospec_draft_begin(
        &mut self,
        draft: Option<&std::sync::Arc<DraftLoraGpu>>,
        root: u32,
        width: usize,
        masked_embeddings: Option<&[Vec<f32>]>,
        mask_token: u32,
    ) -> anyhow::Result<()> {
        self.tree_native_support()?;
        self.m.solospec_draft_support()?;
        let c = &self.m.cfg;
        let ne = c.n_embd;
        ensure!(width > 0 && width <= 64 && width <= self.row_cap,
            "SoloSpec GPU draft block width {width} is invalid (row capacity {})", self.row_cap);
        ensure!(self.pos + width <= self.ctx, "context full ({} tokens; raise --ctx)", self.ctx);
        ensure!(!self.windowed(self.cur), "SoloSpec GPU draft block: sliding K/V window unsupported");
        let drop = self.kv_drop.get(self.cur).copied().unwrap_or(0);
        ensure!(drop == 0, "SoloSpec GPU draft block: dropped-cache-window slot unsupported");
        ensure!(self.rows.is_empty(), "SoloSpec GPU draft block cannot run while step_rows is active");
        if let Some(embs) = masked_embeddings {
            ensure!(embs.len() == width.saturating_sub(1),
                "SoloSpec GPU draft block: {} masked embeddings for {} draft rows", embs.len(), width);
            ensure!(embs.iter().all(|e| e.len() == ne), "SoloSpec GPU draft block: masked embedding width mismatch");
        }
        self.kv_room(width)?;
        let prefix_rows = self.pos - drop;
        // Build draft input rows on host (root embedding, then mask or soft-carry embeddings) and upload once.
        self.host_emb.clear();
        self.host_emb.resize(width * ne, 0.0);
        self.m.embed_into(root, &mut self.host_emb[0..ne]);
        for i in 1..width {
            let dst = &mut self.host_emb[i * ne..(i + 1) * ne];
            match masked_embeddings {
                Some(embs) => dst.copy_from_slice(&embs[i - 1]),
                None => self.m.embed_into(mask_token, dst),
            }
        }
        ensure!(self.host_emb.iter().all(|v| v.is_finite()), "SoloSpec GPU draft block: non-finite input embedding");
        self.gpu.put(&self.host_emb, &self.x, 0)?;
        let pos0 = self.pos;
        let seq = self.begin_seq();
        self.fill_steps_rope(width, seq, |i| (prefix_rows + i) as i32, |i| (pos0 + i) as i32);
        self.flush_steps_rope()?;
        self.ensure_draft_scratch(width)?;
        let scratch = self.draft_scratch.as_ref().unwrap().clone();
        let depths: Vec<i32> = (0..width as i32).collect();
        self.gpu.put(&depths, &scratch.depths, 0)?;
        self.gpu.put(&depths, &scratch.order, 0)?;
        let all_mask = if width >= 64 { u64::MAX } else { (1u64 << width) - 1 };
        let masks: Vec<u64> = vec![all_mask; width];
        self.gpu.put(&masks, &scratch.masks, 0)?;
        let tr = TreeRun {
            prefix_rows,
            tree_base: prefix_rows,
            prefix_logical_start: self.pos - prefix_rows,
            base_logical: self.pos,
            row_depths: (0..width as u32).collect(),
            depths_addr: scratch.depths.addr(),
            order_addr: scratch.order.addr(),
            masks_addr: scratch.masks.addr(),
            dfs_order: (0..width).collect(),
            conv_stack: scratch.conv_stack.clone(),
            conv_work: scratch.conv_work.clone(),
            s_stack: scratch.s_stack.clone(),
            s_work: scratch.s_work.clone(),
            _meta: Vec::new(),
        };
        self.tree_run.replace(Some(tr));
        self.draft_lora_run.replace(draft.cloned());
        Ok(())
    }

    fn solospec_draft_end(&mut self) {
        self.tree_run.replace(None);
        self.draft_lora_run.replace(None);
    }

    /// Run the stable draft forward subgraph (fixed topology: draft scratch metadata, cloned recurrent state stacks,
    /// optional draft LoRA and, when supplied, the fused compact top-K kernel) as a recorded CUDA graph keyed by
    /// width/gq/topology/LoRA/scratch addresses. Host-side embedding/metadata uploads happen before this call; the
    /// graph contains no host copies, allocations or syncs. `finish` (rare stalled-MoE resume) runs outside the graph.
    fn solospec_draft_run(&mut self, width: usize, topk: Option<&crate::backend::SolospecTopkParams>) -> anyhow::Result<()> {
        let gq = gq_min(self.pos, width);
        let topk = topk.copied();
        let lora_tag = self.draft_lora_run.borrow().as_ref().map_or(0u64, |l| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            l.factors.len().hash(&mut h);
            for f in &l.factors {
                (f.layer, f.module.as_str(), f.rank, f.in_dim, f.out_dim, f.scale.to_bits(), f.a.addr(), f.b.addr())
                    .hash(&mut h);
            }
            h.finish()
        });
        let scratch_tag = self.draft_scratch.as_ref().map_or(0u64, |s| {
            s.depths.addr() ^ s.order.addr().rotate_left(11) ^ s.masks.addr().rotate_left(23)
                ^ s.topk_ids.addr().rotate_left(31) ^ s.conv_stack.as_ref().map_or(0, |b| b.addr()).rotate_left(7)
                ^ s.s_stack.as_ref().map_or(0, |b| b.addr()).rotate_left(19)
        });
        let rope = if self.mrope { 2u64 } else { (self.rope_offset != 0) as u64 | (self.windowed(self.cur) as u64) << 2 };
        let key = {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (width, gq as u32, self.cur, rope, lora_tag, scratch_tag, topk.is_some(),
             topk.map_or(0u64, |p| p.logits ^ p.out_ids.rotate_left(13) ^ p.out_lp.rotate_left(29) ^ p.k as u64
                ^ (p.mask_token as u32 as u64) << 32 ^ (p.eos_count as u64) << 40 ^ p.vocab as u64))
                .hash(&mut h);
            (h.finish() & 0x00FF_FFFF_FFFF_FFFF) | (0x05u64 << 56)
        };
        let capture = !self.lora_host && !self.gpu.capturing() && !self.draft_force_uncaptured.get();
        let run = |s: &Self| -> anyhow::Result<()> {
            s.forward(width, gq, None)?;
            if let Some(p) = &topk { s.gpu.solospec_topk(p)?; }
            Ok(())
        };
        if capture {
            self.gpu.graph(key, &mut || run(self))?;
        } else {
            run(self)?;
        }
        let again = self.finish(width, gq, None)?;
        if again {
            // A stalled MoE combine resumed the forward outside the captured graph: recompute compact candidates.
            if let Some(p) = &topk { self.gpu.solospec_topk(p)?; }
        }
        Ok(())
    }

    /// GPU-native SoloSpec draft-block forward: `width` rows starting at the pending `root` token (row 0) and masked
    /// soft-carry rows `1..` (from `masked_embeddings`, else `mask_token`). Full-attention layers run block-bidirectional
    /// attention over the draft block plus causal prefix read-only KV (`attn_tree` with all-row masks); DeltaNet/GDN
    /// layers run a causal recurrence on cloned conv/state scratch stacks. Draft LoRA deltas are applied only in this
    /// forward through the CUDA `lora_delta` kernels. Committed KV rows, recurrent state, PLE rings and verifier state
    /// are untouched (`pos` is not advanced); draft K/V occupies only uncommitted cache rows `pos..pos+width`, which the
    /// next verifier forward or linear step overwrites. Returns pre-output-norm last-layer hidden rows and logits.
    pub fn solospec_draft_forward_gpu(
        &mut self,
        draft: Option<&std::sync::Arc<DraftLoraGpu>>,
        root: u32,
        width: usize,
        masked_embeddings: Option<&[Vec<f32>]>,
        mask_token: u32,
    ) -> anyhow::Result<crate::model::DraftBlockOutput> {
        let ne = self.m.cfg.n_embd;
        let nvoc = self.m.cfg.n_vocab;
        self.solospec_draft_begin(draft, root, width, masked_embeddings, mask_token)?;
        let res = (|| -> anyhow::Result<crate::model::DraftBlockOutput> {
            self.solospec_draft_run(width, None)?;
            let logits_flat = self.gpu.get::<f32>(&self.logits, 0, width * nvoc)?;
            let hidden_flat = self.gpu.get::<f32>(&self.x, 0, width * ne)?;
            ensure!(logits_flat.iter().all(|v| v.is_finite()), "SoloSpec GPU draft block: non-finite logits");
            ensure!(hidden_flat.iter().all(|v| v.is_finite()), "SoloSpec GPU draft block: non-finite hidden state");
            let logits = logits_flat.chunks_exact(nvoc).map(|r| r.to_vec()).collect();
            let hidden = hidden_flat.chunks_exact(ne).map(|r| r.to_vec()).collect();
            Ok(crate::model::DraftBlockOutput { hidden, logits })
        })();
        self.solospec_draft_end();
        res
    }

    /// GPU-native SoloSpec draft-block forward with fused device top-K/log-softmax extraction: runs the same draft
    /// forward as [`Self::solospec_draft_forward_gpu`] but never copies the full vocabulary logits to the host.
    /// Returns only the top-`k` candidate ids/log-probabilities per row, each row's full-vocabulary log-sum-exp and
    /// the hidden rows. Candidate ordering/ties/exclusions match the CPU selection (`mask_token` and `eos` excluded,
    /// finite logits only, `f32::total_cmp` descending then ascending token index). Requires
    /// `Backend::supports_solospec_topk`, `k <= 32`, `width <= 64` and at most 64 EOS ids.
    pub fn solospec_draft_forward_gpu_compact(
        &mut self,
        draft: Option<&std::sync::Arc<DraftLoraGpu>>,
        root: u32,
        width: usize,
        masked_embeddings: Option<&[Vec<f32>]>,
        mask_token: u32,
        k: usize,
        eos: &[u32],
    ) -> anyhow::Result<crate::model::DraftCandidateRows> {
        ensure!(self.gpu.supports_solospec_topk(),
            "SoloSpec GPU compact draft top-K is not supported on backend {}", self.gpu.name());
        let ne = self.m.cfg.n_embd;
        let nvoc = self.m.cfg.n_vocab;
        ensure!(k > 0 && k <= 32 && k <= nvoc, "SoloSpec GPU compact draft K {k} invalid (vocab {nvoc}, max 32)");
        ensure!(eos.len() <= 64, "SoloSpec GPU compact draft: {} EOS tokens (max 64)", eos.len());
        ensure!((mask_token as usize) < nvoc, "SoloSpec GPU compact draft mask token {mask_token} outside vocab {nvoc}");
        self.solospec_draft_begin(draft, root, width, masked_embeddings, mask_token)?;
        let res = (|| -> anyhow::Result<crate::model::DraftCandidateRows> {
            let scratch = self.draft_scratch.as_ref().unwrap().clone();
            let eos_i: Vec<i32> = eos.iter().map(|&v| v as i32).collect();
            if !eos_i.is_empty() { self.gpu.put(&eos_i, &scratch.eos, 0)?; }
            let p = crate::backend::SolospecTopkParams {
                logits: self.logits.addr(), rows: width, vocab: nvoc, k,
                mask_token: mask_token as i32, eos: if eos_i.is_empty() { 0 } else { scratch.eos.addr() },
                eos_count: eos_i.len(), part: scratch.topk_part.addr(), parts: 32,
                out_ids: scratch.topk_ids.addr(), out_lp: scratch.topk_lp.addr(), out_lse: scratch.topk_lse.addr(),
            };
            self.solospec_draft_run(width, Some(&p))?;
            self.gpu.sync()?;
            let ids_raw: Vec<i32> = self.gpu.get::<i32>(&scratch.topk_ids, 0, width * k)?;
            let lp_flat: Vec<f32> = self.gpu.get::<f32>(&scratch.topk_lp, 0, width * k)?;
            let lse: Vec<f32> = self.gpu.get::<f32>(&scratch.topk_lse, 0, width)?;
            let hidden_flat = self.gpu.get::<f32>(&self.x, 0, width * ne)?;
            ensure!(hidden_flat.iter().all(|v| v.is_finite()), "SoloSpec GPU draft block: non-finite hidden state");
            for (row, &v) in lse.iter().enumerate() {
                ensure!(!v.is_nan() && v != f32::INFINITY, "SoloSpec GPU compact draft: non-finite logsumexp in row {row}: {v}");
            }
            ensure!(lp_flat.iter().all(|v| !v.is_nan() && *v != f32::INFINITY), "SoloSpec GPU compact draft: non-finite log-probability");
            let mut ids = Vec::with_capacity(width);
            for (row, chunk) in ids_raw.chunks_exact(k).enumerate() {
                let mut r = Vec::with_capacity(k);
                for &id in chunk {
                    ensure!(id >= 0 && (id as usize) < nvoc,
                        "SoloSpec GPU compact draft candidate selection: row {row} has fewer than K {k} eligible tokens (id {id})");
                    r.push(id as u32);
                }
                ids.push(r);
            }
            let logprobs = lp_flat.chunks_exact(k).map(|r| r.to_vec()).collect();
            let hidden = hidden_flat.chunks_exact(ne).map(|r| r.to_vec()).collect();
            Ok(crate::model::DraftCandidateRows { hidden, ids, logprobs, lse })
        })();
        self.solospec_draft_end();
        res
    }

    /// Whether this model/backend can run the native CUDA tree forward kernels (tree attention + branch-state
    /// conv/DeltaNet). Unsupported model configs still support `verify_tree_*` through the exact per-path fallback.
    pub fn tree_native_supported(&self) -> bool { self.tree_native_support().is_ok() }

    /// Pure KLSB tree guard shared with tests: a sidecar-backed model must run exact kernels on every verifier row.
    fn tree_klsb_guard_check(has_sidecar: bool, backend_supports: bool, backend_name: &str,
                             dense_missing: &[String], cache_missing: &[usize]) -> anyhow::Result<()> {
        if !has_sidecar { return Ok(()); }
        ensure!(backend_supports,
            "KLSB exact tree guard: a KLSB sidecar is attached but backend {backend_name} has no exact KLSB kernel path; refusing lossy verifier rows");
        if let Some(name) = dense_missing.first() {
            bail!("KLSB exact tree guard: tensor {name} is Q4_0 without a KLSB sidecar; refusing lossy verifier rows");
        }
        if let Some(&il) = cache_missing.first() {
            bail!("KLSB exact tree guard: layer {il} expert cache has a Q4_0 matrix without exact KLSB source; refusing lossy verifier rows");
        }
        Ok(())
    }

    fn check_tree_klsb_guard(&self) -> anyhow::Result<()> {
        if self.m.w.g.klsb().is_none() {
            return Self::tree_klsb_guard_check(false, self.gpu.supports_klsb(), self.gpu.name(), &[], &[]);
        }
        let c = &self.m.cfg;
        let mut dense_missing = Vec::new();
        for (name, info) in &self.m.w.g.tensors {
            let main = name == "output.weight" || name == "token_embd.weight"
                || (0..c.n_layer).any(|il| name.starts_with(&format!("blk.{il}.")));
            if !main || cpu_only(name) { continue; }
            if GgmlType::from_u32(info.ty)? == GgmlType::Q4_0 {
                let t = self.m.w.get(name)?;
                if self.m.klsb_slice(&t).is_none() { dense_missing.push(name.clone()); }
            }
        }
        let mut cache_missing = Vec::new();
        if let Some(cache) = &self.cache {
            for il in self.first..self.first + self.layers.len() {
                if let Some(lx) = cache.layer(il) {
                    if lx.mats.iter().any(|mat| mat.ty == GgmlType::Q4_0 && !mat.klsb_source()) {
                        cache_missing.push(il);
                    }
                }
            }
        }
        Self::tree_klsb_guard_check(true, self.gpu.supports_klsb(), self.gpu.name(), &dense_missing, &cache_missing)
    }

    fn tree_native_support(&self) -> anyhow::Result<()> {
        if self.next.is_some() || self.first != 0 || !self.rpc.is_empty() {
            bail!("tree native forward requires a single unsplit model part");
        }
        if !self.gpu.supports_tree_verification() || self.gpu.tree_verify_rows() < 2 {
            bail!("tree verification is not supported on backend {}", self.gpu.name());
        }
        if self.tree_force_fallback.get() {
            bail!("tree native forward disabled by test hook (exact per-path fallback)");
        }
        let c = &self.m.cfg;
        if c.hc_n > 0 || c.mhc_streams > 0 { bail!("tree native forward: hyper-connections/mHC unsupported"); }
        if c.hadamard.is_some() { bail!("tree native forward: Hadamard-rotated weights unsupported"); }
        if c.n_embd_ple > 0 || self.ple_ring.is_some() || self.qsa.is_some() {
            bail!("tree native forward: PLE/QSA unsupported");
        }
        if self.mrope || self.rope_offset != 0 { bail!("tree native forward: M-RoPE/rope offset unsupported"); }
        if self.windowed(self.cur) { bail!("tree verification: sliding K/V cache window unsupported"); }
        if !self.m.loras.is_empty() || self.lora_host || self.lora_host_deltas {
            bail!("tree native forward: LoRA adapters unsupported");
        }
        if self.dflash.is_some() || self.ext_draft.is_some() || self.mtp.as_ref().is_some_and(|h| h.eagle.is_some()) {
            bail!("tree native forward: draft heads unsupported");
        }
        if c.arch == "minicpm5_moe" { bail!("tree native forward: MiniCPM5 attention path unsupported"); }
        if (0..c.n_layer).any(crate::host_attn::on_host) { bail!("tree native forward: host KV cache unsupported"); }
        if !self.rows.is_empty() { bail!("tree native forward: step_rows active"); }
        for (i, l) in self.layers.iter().enumerate() {
            if l.hc.is_some() || l.mhc.is_some() || l.ple.is_some() {
                bail!("tree native forward: layer {i} hyper-connection/PLE unsupported");
            }
            match &l.mixer {
                Mixer::Delta { .. } => {}
                Mixer::Attn { qsa, gate, qn, kn, .. } => {
                    if qsa.is_some() { bail!("tree native forward: QSA layer {i} unsupported"); }
                    if gate.is_some() { bail!("tree native forward: gated attention layer {i} unsupported"); }
                    if qn.is_none() || kn.is_none() { bail!("tree native forward: missing Q/K norm on layer {i}"); }
                }
            }
        }
        self.check_tree_klsb_guard()?;
        Ok(())
    }

    fn tree_common_check(&self, layout: &crate::spec_tree::TreeVerificationLayout) -> anyhow::Result<()> {
        if !self.gpu.supports_tree_verification() || self.gpu.tree_verify_rows() < 2 {
            bail!("tree verification is not supported on backend {} (tree capacity {})", self.gpu.name(), self.gpu.tree_verify_rows());
        }
        if self.next.is_some() || self.first != 0 || !self.rpc.is_empty() {
            bail!("tree verification requires a single unsplit model part");
        }
        if !self.rows.is_empty() { bail!("tree verification cannot run while step_rows is active"); }
        if self.windowed(self.cur) { bail!("tree verification: sliding K/V cache window unsupported"); }
        if self.dflash.is_some() || self.ext_draft.is_some() { bail!("tree verification: draft model state unsupported"); }
        layout.validate().map_err(|e| anyhow::anyhow!("invalid tree verification layout: {e}"))?;
        ensure!(!layout.is_empty(), "tree verification layout has no rows");
        ensure!(layout.tokens.first() == Some(&layout.root_token), "tree verification layout root token mismatch");
        ensure!(layout.len() <= self.tree_capacity(),
            "tree verification layout has {} rows but runtime capacity is {} (STRATA_TREE_ROWS)", layout.len(), self.tree_capacity());
        self.check_tree_klsb_guard()?;
        Ok(())
    }

    fn put_embed_tree(&mut self, tokens: &[u32]) -> anyhow::Result<()> {
        if self.ple_ring.is_some() { bail!("tree native forward: PLE n-gram context is unsupported"); }
        let (hc, ne) = (self.m.cfg.hc_n.max(1), self.m.cfg.n_embd);
        let n = tokens.len() * hc * ne;
        self.host_emb.clear();
        self.host_emb.resize(n, 0.0);
        for (i, &t) in tokens.iter().enumerate() {
            let base = i * hc * ne;
            self.m.embed_into(t, &mut self.host_emb[base..base + ne]);
            for h in 1..hc {
                let (head, tail) = self.host_emb.split_at_mut(base + h * ne);
                let src = &head[base..base + ne];
                tail[..ne].copy_from_slice(src);
            }
        }
        for r in &mut self.rpc { r.step(self.pos, tokens.len(), &mut self.host_emb)?; }
        self.gpu.put(&self.host_emb, &self.x, 0)?;
        Ok(())
    }

    fn tree_forward_native(&mut self, layout: &crate::spec_tree::TreeVerificationLayout) -> anyhow::Result<()> {
        self.tree_native_support()?;
        let nt = layout.len();
        ensure!((1..=self.row_cap).contains(&nt) && nt <= 64, "tree forward: {nt} rows (row capacity {})", self.row_cap);
        ensure!(self.pos + nt <= self.ctx, "context full ({} tokens; raise --ctx)", self.ctx);
        ensure!(!self.windowed(self.cur), "tree verification: sliding K/V cache window unsupported");
        self.kv_room(nt)?;
        let drop = self.kv_drop.get(self.cur).copied().unwrap_or(0);
        ensure!(!self.windowed(self.cur) && drop == 0, "tree verification: dropped-cache-window slot unsupported");
        let seq = self.begin_seq();
        self.put_embed_tree(&layout.tokens)?;
        let prefix_rows = self.pos - drop;
        let rope_pos: Vec<i32> = layout.depths.iter().map(|&d| (self.pos + d as usize) as i32 + self.rope_offset).collect();
        self.fill_steps_rope(nt, seq, |i| (prefix_rows + i) as i32, |i| rope_pos[i]);
        self.flush_steps_rope()?;
        let depths: Vec<i32> = layout.depths.iter().map(|&d| d as i32).collect();
        let mut masks = Vec::with_capacity(nt);
        for row in 0..nt {
            let mut m = layout.ancestor_masks[row].first().copied().unwrap_or(0);
            m |= 1u64 << row;
            masks.push(m);
        }
        let depths_buf = self.gpu.zeros::<i32>(nt)?;
        self.gpu.put(&depths, &depths_buf, 0)?;
        let masks_buf = self.gpu.zeros::<u64>(nt)?;
        self.gpu.put(&masks, &masks_buf, 0)?;
        let (depths_addr, masks_addr) = (depths_buf.addr(), masks_buf.addr());
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); nt];
        for row in 1..nt {
            if let Some(par) = layout.parent_of(row) {
                ensure!(par < row && par < nt, "tree layout row {row} parent {par} is not before it");
                children[par].push(row);
            }
        }
        let mut dfs_order = Vec::with_capacity(nt);
        let mut stack = vec![0usize];
        while let Some(row) = stack.pop() {
            dfs_order.push(row);
            for &ch in children[row].iter().rev() { stack.push(ch); }
        }
        ensure!(dfs_order.len() == nt, "tree layout is not a connected rooted tree");
        let order_buf = self.gpu.zeros::<i32>(nt)?;
        let order_i: Vec<i32> = dfs_order.iter().map(|&r| r as i32).collect();
        self.gpu.put(&order_i, &order_buf, 0)?;
        let order_addr = order_buf.addr();
        let row_depths = layout.depths.clone();
        let has_delta = self.layers.iter().any(|l| matches!(l.mixer, Mixer::Delta { .. }));
        let (conv_stack, conv_work, s_stack, s_work) = if has_delta {
            let mut conv_bytes_max = 0usize;
            let mut s_bytes_max = 0usize;
            for l in &self.layers {
                if let Mixer::Delta { conv, s, .. } = &l.mixer {
                    conv_bytes_max = conv_bytes_max.max(conv[self.cur].len());
                    s_bytes_max = s_bytes_max.max(s[self.cur].len());
                }
            }
            let slots = layout.max_depth as usize + 2;
            let alloc = |bytes: usize| -> anyhow::Result<Buf> {
                self.gpu.zeros::<f32>(bytes.div_ceil(4).max(1))
            };
            (Some(alloc(slots * conv_bytes_max.max(4))?), Some(alloc(conv_bytes_max.max(4))?),
             Some(alloc(slots * s_bytes_max.max(4))?), Some(alloc(s_bytes_max.max(4))?))
        } else { (None, None, None, None) };
        let tr = TreeRun {
            prefix_rows,
            tree_base: prefix_rows,
            prefix_logical_start: self.pos - prefix_rows,
            base_logical: self.pos,
            row_depths,
            depths_addr,
            order_addr,
            masks_addr,
            dfs_order,
            conv_stack,
            conv_work,
            s_stack,
            s_work,
            _meta: vec![depths_buf, masks_buf, order_buf],
        };
        self.tree_run.replace(Some(tr));
        let gq = gq_min(self.pos, nt);
        let r = (|| -> anyhow::Result<()> {
            self.forward(nt, gq, None)?;
            self.finish(nt, gq, None)?;
            Ok(())
        })();
        self.tree_run.replace(None);
        r
    }

    fn forward_path_tokens(&mut self, tokens: &[u32], want_logits: bool) -> anyhow::Result<Vec<f32>> {
        let nvoc = self.m.cfg.n_vocab;
        let tmax = self.tmax().max(1);
        let mut last = Vec::new();
        for chunk in tokens.chunks(tmax) {
            let n = chunk.len();
            self.verify_run(chunk)?;
            let t = self.tail();
            let read = |t: &Self| -> anyhow::Result<Vec<f32>> {
                t.gpu.get::<f32>(&t.logits, (n - 1) * nvoc, nvoc)
            };
            let mut logits = if want_logits { read(t)? } else { Vec::new() };
            if t.finish(n, gq_min(self.pos, n), None)? && want_logits {
                logits = read(self.tail())?;
            }
            self.after_forward(n)?;
            last = logits;
        }
        Ok(last)
    }

    fn tree_fallback_logits(&mut self, layout: &crate::spec_tree::TreeVerificationLayout) -> anyhow::Result<Vec<f32>> {
        let nvoc = self.m.cfg.n_vocab;
        let nt = layout.len();
        let max_path = layout.max_depth as usize + 1;
        ensure!(self.pos + max_path <= self.ctx, "context full for tree path ({} + {} > {})", self.pos, max_path, self.ctx);
        self.save_state()?;
        let mut flat = vec![0f32; nt * nvoc];
        let mut result: anyhow::Result<()> = Ok(());
        for row in 0..nt {
            let toks = match layout.path_tokens(row) {
                Some(t) if !t.is_empty() => t,
                _ => { result = Err(anyhow::anyhow!("tree layout row {row} has no path tokens")); break; }
            };
            if let Err(e) = self.restore_state() {
                result = Err(e); break;
            }
            match self.forward_path_tokens(&toks, true) {
                Ok(last) if last.len() == nvoc => flat[row * nvoc..(row + 1) * nvoc].copy_from_slice(&last),
                Ok(last) => { result = Err(anyhow::anyhow!("tree fallback row {row}: got {} logits, expected {nvoc}", last.len())); break; }
                Err(e) => { result = Err(e); break; }
            }
        }
        let restore = self.restore_state();
        result?;
        restore?;
        Ok(flat)
    }

    fn tree_commit_native(&mut self, layout: &crate::spec_tree::TreeVerificationLayout, committed_rows: &[usize]) -> anyhow::Result<()> {
        let committed = committed_rows.len();
        let tokens: Vec<u32> = committed_rows.iter().map(|&r| layout.tokens[r]).collect();
        if self.has_delta() {
            // Prefix DeltaNet/conv state is still untouched (tree branching used scratch stacks): replay the accepted
            // path linearly so the committed recurrent state and KV rows advance exactly as sequential verification.
            let _ = self.forward_path_tokens(&tokens, false)?;
            return Ok(());
        }
        let cap = self.kv_rows();
        ensure!(cap > 0, "tree commit: no KV rows");
        let drop = self.kv_drop.get(self.cur).copied().unwrap_or(0);
        let prefix_rows = self.pos - drop;
        for l in &self.layers {
            if let Mixer::Attn { kc, vc, .. } = &l.mixer {
                for b in [&kc[self.cur], &vc[self.cur]] {
                    ensure!(b.len() % cap == 0, "tree commit: KV buffer {} bytes is not a whole number of rows ({cap})", b.len());
                    let row_bytes = b.len() / cap;
                    for (i, &row) in committed_rows.iter().enumerate() {
                        ensure!(row < self.tree_capacity() && row + prefix_rows < cap, "tree commit: row {row} outside KV cache");
                        let (src_row, dst_row) = (prefix_rows + row, prefix_rows + i);
                        if src_row != dst_row {
                            ensure!(src_row > dst_row, "tree commit: non-prefix-order copy {src_row} -> {dst_row}");
                            self.gpu.dtod(b, src_row * row_bytes, b, dst_row * row_bytes, row_bytes)?;
                        }
                    }
                }
            }
        }
        self.after_forward(committed)?;
        Ok(())
    }

    fn tree_argmax_row(row: &[f32]) -> anyhow::Result<u32> {
        let mut best: Option<(u32, f32)> = None;
        for (i, &v) in row.iter().enumerate() {
            if !v.is_finite() { continue; }
            match best {
                None => best = Some((i as u32, v)),
                Some((bi, bv)) => {
                    if v > bv || (v == bv && (i as u32) < bi) { best = Some((i as u32, v)); }
                }
            }
        }
        best.map(|(i, _)| i).ok_or_else(|| anyhow::anyhow!("tree verification: non-finite logits row"))
    }

    fn tree_verify_impl(&mut self, layout: &crate::spec_tree::TreeVerificationLayout,
                        greedy: bool, smp: Option<&Sampler>, seed: u64) -> anyhow::Result<TreeVerifyOutput> {
        self.tree_common_check(layout)?;
        let _ = self.prefetch_ple_tree(layout);
        if !greedy {
            let smp = smp.context("sampled tree verification requires a sampler")?;
            crate::ops::tree_sampling_eligible(smp)?;
        }
        let nvoc = self.m.cfg.n_vocab;
        let nt = layout.len();
        let native = self.tree_native_support().is_ok();
        let logits = if native {
            self.tree_forward_native(layout)?;
            self.gpu.get::<f32>(&self.logits, 0, nt * nvoc)?
        } else {
            self.tree_fallback_logits(layout)?
        };
        ensure!(logits.len() == nt * nvoc, "tree verification: {} logits, expected {}", logits.len(), nt * nvoc);
        let mut argmax = Vec::with_capacity(nt);
        let mut target_distributions = Vec::with_capacity(nt);
        for row in logits.chunks_exact(nvoc) {
            let am = Self::tree_argmax_row(row)?;
            if greedy {
                target_distributions.push(vec![(am, 1.0)]);
            } else {
                let smp = smp.unwrap();
                target_distributions.push(smp.tree_target_distribution(row)?);
            }
            argmax.push(am);
        }
        let (accepted_tokens, committed_rows, next_token, next_token_prob) = if greedy {
            let gv = crate::spec_tree::verify_layout_greedy(layout, &target_distributions)
                .map_err(|e| anyhow::anyhow!("tree greedy verification: {e}"))?;
            let mut rows = vec![0usize];
            let mut cur = 0usize;
            for &tok in &gv.accepted_tokens {
                let child = layout.child_row_by_token(cur, tok)
                    .ok_or_else(|| anyhow::anyhow!("tree greedy verification: accepted token {tok} has no live child row"))?;
                rows.push(child);
                cur = child;
            }
            (gv.accepted_tokens, rows, gv.next_token, 1.0f32)
        } else {
            let sv = crate::spec_tree::verify_layout_sampled_target_seeded(layout, &target_distributions, seed)
                .map_err(|e| anyhow::anyhow!("tree sampled verification: {e}"))?;
            let mut rows = vec![0usize];
            rows.extend(sv.committed_rows.iter().copied());
            (sv.accepted_tokens, rows, sv.next_token, sv.next_token_prob)
        };
        let committed_tokens: Vec<u32> = committed_rows.iter().map(|&r| layout.tokens[r]).collect();
        let committed_count = committed_rows.len();
        if native {
            self.tree_commit_native(layout, &committed_rows)?;
        } else {
            self.forward_path_tokens(&committed_tokens, false)?;
        }
        Ok(TreeVerifyOutput {
            rows: nt,
            n_vocab: nvoc,
            logits,
            argmax,
            target_distributions,
            accepted_tokens,
            committed_rows,
            committed_tokens,
            next_token,
            next_token_prob,
            committed_count,
            native_tree_forward: native,
        })
    }

    /// Hint-only candidate token prefetch for speculative/ngram/TreeGraft token lists: warms the bounded PLE row cache
    /// (host/pinned) for tokens that share the current `ple_prev` without mutating PLE history or outputs.
    pub fn prefetch_ple_candidates(&self, tokens: &[u32]) -> usize {
        if self.ple_ring.is_none() || tokens.is_empty() || !self.m.ple_prefetch_enabled() { return 0; }
        self.m.prefetch_ple_tokens(self.ple_prev, tokens)
    }

    /// Hint-only sequence prefetch for a known draft/verify token sequence (advances a local copy of `prev`).
    pub fn prefetch_ple_sequence_candidates(&self, tokens: &[u32]) -> usize {
        if self.ple_ring.is_none() || tokens.is_empty() || !self.m.ple_prefetch_enabled() { return 0; }
        self.m.prefetch_ple_sequence(self.ple_prev, tokens)
    }

    /// Hint-only prefetch for a TreeGraft layout: its candidate token list via `prefetch_ple_tokens` plus each live
    /// row's root-to-row path via `prefetch_ple_sequence` (bounded cache, no output/state change).
    pub fn prefetch_ple_tree(&self, layout: &crate::spec_tree::TreeVerificationLayout) -> usize {
        if self.ple_ring.is_none() || layout.is_empty() || !self.m.ple_prefetch_enabled() { return 0; }
        let mut n = self.m.prefetch_ple_tokens(self.ple_prev, &layout.tokens);
        for r in 0..layout.len() {
            if let Some(path) = layout.path_tokens(r) { n += self.m.prefetch_ple_sequence(self.ple_prev, &path); }
        }
        n
    }

    /// Verify a shared draft tree greedily against the GPU target model, commit the accepted path (KV gather or
    /// recurrent-state replay), advance `pos`, and return per-row logits/distributions plus the EOS-agnostic next token.
    /// Uses the native CUDA tree forward when supported and falls back to exact per-path verification otherwise.
    pub fn verify_tree_greedy(&mut self, layout: &crate::spec_tree::TreeVerificationLayout) -> anyhow::Result<TreeVerifyOutput> {
        self.tree_verify_impl(layout, true, None, 0)
    }

    /// Verify a shared draft tree with the target-sampling-match law: validates tree-sampling eligibility of `smp`,
    /// draws one target sample per visited row from the sampler's effective truncated distribution, commits the
    /// accepted path, advances `pos`, and returns the outcome plus the bonus token sampled at the stopping row.
    pub fn verify_tree_sampled_target(&mut self, layout: &crate::spec_tree::TreeVerificationLayout,
                                      smp: &Sampler, seed: u64) -> anyhow::Result<TreeVerifyOutput> {
        self.tree_verify_impl(layout, false, Some(smp), seed)
    }

    /// `step` that returns the greedy next token (argmax of the logits, first on ties) instead of the logits.
    pub fn step_greedy(&mut self, token: u32) -> anyhow::Result<u32> {
        Ok(self.verify_greedy(&[token], |_| 0)?.1)
    }

    /// Run up to `TMAX` tokens at positions pos.. in one forward (each weight read once); returns logits per token.
    /// Hidden state t stays in row t of `x` (see `mtp_draft`).
    pub fn verify(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<Vec<f32>>> {
        let nvoc = self.m.cfg.n_vocab;
        let logits = self.verify_flat(tokens)?;
        Ok(logits.chunks(nvoc).map(|c| c.to_vec()).collect())
    }

    /// Flat version of `verify`: single contiguous `tokens.len() * n_vocab` buffer with zero per-row copy.
    fn verify_flat(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
        let nvoc = self.m.cfg.n_vocab;
        self.verify_run(tokens)?;
        let t = self.tail();
        let mut logits = t.gpu.get::<f32>(&t.logits, 0, tokens.len() * nvoc)?;
        if t.finish(tokens.len(), gq_min(self.pos, tokens.len()), None)? { logits = t.gpu.get::<f32>(&t.logits, 0, tokens.len() * nvoc)?; }
        self.after_forward(tokens.len())?;
        Ok(logits)
    }

    /// Verify sampled (`smp.temp > 0`) speculative `toks = [t, d_1..d_m]` using:
    /// 1) GPU `topk_rows` (1 KB D2H instead of 4-6 MB D2H) when `smp.can_use_topk(32)`;
    /// 2) Zero-clone `verify_flat` + in-place `pick_mut`/`accept_mut` fallback otherwise.
    fn verify_spec_sampled(&mut self, toks: &[u32], smp: &mut Sampler) -> anyhow::Result<(usize, u32)> {
        let (m, nvoc) = (toks.len() - 1, self.m.cfg.n_vocab);
        const K_GPU: usize = 32;
        if smp.can_use_topk(K_GPU) && std::env::var_os("STRATA_NO_GPU_TOPK").is_none() {
            self.verify_run(toks)?;
            let t = self.tail();
            let mut tk = t.gpu.topk_rows(t.logits.addr(), nvoc, toks.len(), K_GPU)?;
            if t.finish(toks.len(), gq_min(self.pos, toks.len()), None)? {
                tk = t.gpu.topk_rows(t.logits.addr(), nvoc, toks.len(), K_GPU)?;
            }
            self.after_forward(toks.len())?;
            if let Some(tk) = tk {
                let mut n = 0;
                loop {
                    let row_tk = &tk[n * K_GPU..(n + 1) * K_GPU];
                    if n == m {
                        if let Some(x) = smp.pick_topk(row_tk)? { return Ok((n, x as u32)); }
                        let mut row = self.tail().gpu.get::<f32>(&self.tail().logits, n * nvoc, nvoc)?;
                        return Ok((n, smp.pick_mut(&mut row)? as u32));
                    }
                    match smp.accept_topk(row_tk, toks[n + 1] as usize)? {
                        Some(None) => n += 1,
                        Some(Some(x)) => return Ok((n, x as u32)),
                        None => {
                            let mut row = self.tail().gpu.get::<f32>(&self.tail().logits, n * nvoc, nvoc)?;
                            match smp.accept_mut(&mut row, toks[n + 1] as usize)? {
                                None => n += 1,
                                Some(x) => return Ok((n, x as u32)),
                            }
                        }
                    }
                }
            }
            let mut l = self.tail().gpu.get::<f32>(&self.tail().logits, 0, toks.len() * nvoc)?;
            let mut n = 0;
            loop {
                let row = &mut l[n * nvoc..(n + 1) * nvoc];
                if n == m { return Ok((n, smp.pick_mut(row)? as u32)); }
                match smp.accept_mut(row, toks[n + 1] as usize)? { None => n += 1, Some(x) => return Ok((n, x as u32)) }
            }
        }
        let mut l = self.verify_flat(toks)?;
        let mut n = 0;
        loop {
            let row = &mut l[n * nvoc..(n + 1) * nvoc];
            if n == m { return Ok((n, smp.pick_mut(row)? as u32)); }
            match smp.accept_mut(row, toks[n + 1] as usize)? { None => n += 1, Some(x) => return Ok((n, x as u32)) }
        }
    }

    /// Single-token sampled step (`smp.temp > 0`) using GPU `topk_rows` when eligible.
    fn step_sampled(&mut self, t: u32, smp: &mut Sampler) -> anyhow::Result<u32> {
        Ok(self.verify_spec_sampled(&[t], smp)?.1)
    }

    /// `verify` for greedy speculation: `keep` gets the argmax of every row; returns its row n and that row's argmax.
    fn verify_greedy(&mut self, tokens: &[u32], keep: impl FnOnce(&[u32]) -> usize) -> anyhow::Result<(usize, u32)> {
        // A growing K/V grows here too (a long greedy decode passes the cap the prompt reserved).
        let (nt, nvoc) = (tokens.len(), self.m.cfg.n_vocab);
        if self.pos + nt > self.ctx { bail!("context full ({} tokens; raise --ctx)", self.ctx); }
        self.decode_entry_hook();
        self.kv_room(nt)?;
        self.dflash_commit_ctx()?;
        let prof = std::env::var_os("STRATA_VK_PROF").is_some();
        let t0 = prof.then(std::time::Instant::now);
        let seq = self.begin_seq();
        self.put_embed(tokens)?;
        let (pos, drop, roff) = (self.pos, self.kv_drop.get(self.cur).copied().unwrap_or(0), self.rope_offset);
        self.fill_steps_rope(nt, seq, |t| (pos + t - drop) as i32, |t| (pos + t) as i32 + roff);
        self.flush_steps_rope()?;
        let t1 = prof.then(std::time::Instant::now);
        self.pass(nt)?;
        let t2 = prof.then(std::time::Instant::now);
        let t = self.tail();
        let g = &t.gpu;
        g.argmax_rows(t.logits.addr(), nvoc, nt, t.amax.addr())?;
        let mut am: Vec<u32> = g.get::<i32>(&t.amax, 0, nt)?.into_iter().map(|x| x as u32).collect();
        if t.finish(nt, gq_min(self.pos, nt), None)? {
            g.argmax_rows(t.logits.addr(), nvoc, nt, t.amax.addr())?;
            am = g.get::<i32>(&t.amax, 0, nt)?.into_iter().map(|x| x as u32).collect();
        }
        // Device-argmax path taken (item 5): only the `nt` argmax words were read back, no full-vocab dtoh.
        self.argmax_device += 1;
        let n = keep(&am);
        let t3 = prof.then(std::time::Instant::now);
        self.after_forward(nt)?;
        if let (Some(t0), Some(t1), Some(t2), Some(t3)) = (t0, t1, t2, t3) {
            let t4 = std::time::Instant::now();
            crate::say!("greedy_prof pos={} nt={}: embed_htod={:.1}us pass_submit={:.1}us gpu_wait_dtoh={:.1}us after_experts={:.1}us total={:.1}us",
                self.pos, nt, (t1 - t0).as_secs_f64() * 1e6, (t2 - t1).as_secs_f64() * 1e6, (t3 - t2).as_secs_f64() * 1e6, (t4 - t3).as_secs_f64() * 1e6, (t4 - t0).as_secs_f64() * 1e6);
        }
        Ok((n, am[n]))
    }

    /// Enqueue the forward of `verify` (no logits copy).
    fn verify_run(&mut self, tokens: &[u32]) -> anyhow::Result<()> {
        let nt = tokens.len();
        if !(1..=self.tmax()).contains(&nt) { bail!("verify: {nt} tokens (1 to {})", self.tmax()); }
        if self.pos + nt > self.ctx { bail!("context full ({} tokens; raise --ctx)", self.ctx); }
        self.decode_entry_hook();
        self.kv_room(nt)?;
        self.dflash_commit_ctx()?;
        let seq = self.begin_seq();
        self.put_embed(tokens)?;
        let (pos, drop, roff) = (self.pos, self.kv_drop.get(self.cur).copied().unwrap_or(0), self.rope_offset);
        self.fill_steps_rope(nt, seq, |t| (pos + t - drop) as i32, |t| (pos + t) as i32 + roff);
        self.flush_steps_rope()?;
        self.pass(nt)
    }

    /// Save the DeltaNet and conv states (KV needs no copy: rewinding `pos` is enough).
    pub fn save_state(&mut self) -> anyhow::Result<()> {
        self.dflash_commit_ctx()?;
        let g = &self.gpu;
        if self.saved.is_empty() { self.saved = alloc_saved(&**g, &self.layers, self.seqs.len() > 1)?; }
        let mut it = self.saved.iter();
        for l in &self.layers {
            if let Mixer::Delta { conv, s, .. } = &l.mixer {
                let (conv, s) = (&conv[self.cur], &s[self.cur]);
                let (bc, bs) = it.next().unwrap();
                g.dtod(conv, 0, bc, 0, conv.len())?;
                g.dtod(s, 0, bs, 0, s.len())?;
            }
        }
        if let Some(h) = &self.mtp {
            let src = h.eagle.as_ref().map_or(&self.x, |e| &e.cur_g);
            g.dtod(src, 0, &h.saved_x, 0, h.saved_x.len())?;
        }
        if let Some(pr) = &self.ple_ring { let (r, sr) = &pr[self.cur]; g.dtod(r, 0, sr, 0, r.len())?; }
        if let Some(q) = &self.qsa { let (r, sr) = (&q.ring[self.cur], &q.saved[self.cur]); g.dtod(r, 0, sr, 0, r.len())?; }
        self.saved_ple_prev = self.ple_prev;
        self.saved_pos = self.pos;
        self.saved_ids.clear();
        for r in &mut self.rpc { r.send(rpc::SAVE_STATE, &[])?; }
        if let Some(n) = self.next.as_mut() { n.save_state()?; }
        Ok(())
    }

    /// After a reply to a `prefill_cached` prompt: make the state after prompt + `fed` (the tokens decode fed) the
    /// saved one, so the next turn, whose history holds the reply, does not prefill it again. The state saved at the
    /// end of the history moves to the host stash (its KV rows stay in place): a next prompt that renders the reply
    /// differently (reasoning dropped) restarts from there, as before. `row` is the hidden row of the last token fed
    /// (decode's `row`, which the next `spec_step` would read). `drop`: trailing tokens of `fed` the next history
    /// leaves out (templates trim the reply's trailing whitespace); when the last `spec_step` verified them, the state
    /// goes back to before them (`rollback`, as a rejected draft does), or to the state `mark_reply` saved there;
    /// else the whole reply is kept.
    pub fn keep_reply(&mut self, fed: &[u32], row: usize, drop: usize) -> anyhow::Result<()> {
        let n = self.reply_base.len() + fed.len();
        if self.reply_base.is_empty() || fed.is_empty() || self.pos != n || self.windowed(self.cur) {
            crate::detail!("reply cache: not kept (prompt {}, fed {}, pos {})", self.reply_base.len(), fed.len(), self.pos);
            return Ok(());
        }
        // `row` > 0: the last `spec_step` / `hybrid_spec_step` verified `row` + 1 tokens and kept them, so its
        // snapshots hold the states inside it. A plain step (row 0) or non-MTP drafter leaves the reply whole.
        let (fed, row) = if drop > 0 && drop <= row && drop < fed.len() && !self.has_dflash()
            && !self.has_ext_draft() && self.tail().mtp.is_some() {
            let keep = row + 1 - drop;
            self.rollback(self.pos - row - 1, keep)?;
            self.tail_mut().mtp.as_mut().unwrap().pend.truncate(keep - 1);
            crate::detail!("reply cache: {drop} trailing tokens dropped");
            (&fed[..fed.len() - drop], keep - 1)
        } else if drop > 0 && drop < fed.len() && std::mem::take(&mut self.reply_mark) == n - drop
            && self.tail().mtp.as_ref().is_none_or(|h| h.pos + 1 >= n - drop) {
            // The whitespace began before the last `spec_step`: the state `mark_reply` saved before it. The draft
            // head's entries before it come from main rows (the step after the mark ran them).
            let mut ids = std::mem::take(&mut self.reply_base);
            ids.extend_from_slice(&fed[..fed.len() - drop]);
            crate::detail!("reply cache: kept {} tokens ({} of reply, {drop} trailing dropped)", ids.len(), fed.len() - drop);
            (self.saved_ids, self.saved_owner) = (ids, self.owner);
            self.reply_kept = true;
            return Ok(());
        } else { (fed, row) };
        // The draft head: the entries of the drafts accepted last (made from draft hidden states) are redone from
        // the main rows, and the saved row is the last token's, as `spec_step` would do next. A head that fell
        // behind (plain steps near the context end) keeps no reply: `restore_state` takes it as filled.
        let pos = self.pos;
        let t = self.tail_mut();
        if let Some(h) = t.mtp.as_mut() {
            let pend = std::mem::take(&mut h.pend);
            if !pend.is_empty() && pend.len() == row { let hid = t.row_ptr(0); t.mtp_run(&pend, hid, false)?; }
            if t.mtp.as_ref().unwrap().pos + 1 != pos {
                crate::detail!("reply cache: not kept (draft head behind)");
                return Ok(());
            }
        }
        self.save_reply_state(row)?;
        let mut ids = std::mem::take(&mut self.reply_base);
        ids.extend_from_slice(fed);
        crate::detail!("reply cache: kept {} tokens ({} of reply)", ids.len(), fed.len());
        (self.saved_ids, self.saved_owner) = (ids, self.owner);
        self.reply_kept = true;
        Ok(())
    }

    /// Inside a reply, before decode feeds a token that starts trailing whitespace (`fed` tokens of the reply fed,
    /// `row` the hidden row of the last): save the state here, as `keep_reply` would. A reply that ends in this
    /// whitespace keeps the state before it even when the last `spec_step` did not verify all of it.
    pub fn mark_reply(&mut self, fed: usize, row: usize) -> anyhow::Result<()> {
        if self.reply_base.is_empty() || fed == 0 || self.pos != self.reply_base.len() + fed || self.windowed(self.cur)
            || (self.ngram.is_some() && self.tail().mtp.is_none()) || self.has_dflash() || self.has_ext_draft() { return Ok(()); }
        self.save_reply_state(row)?;
        self.reply_mark = self.pos;
        Ok(())
    }

    /// `save_state` inside a reply (`row`: the hidden row of the last token fed). The state saved at the end of the
    /// history moves to the host stash first.
    fn save_reply_state(&mut self, row: usize) -> anyhow::Result<()> {
        if self.rpc.is_empty() && !self.saved_ids.is_empty() && self.saved_pos == self.saved_ids.len() && self.saved_owner == self.owner {
            let (ids, owner) = (self.saved_ids.clone(), self.saved_owner);
            let mut p = Some(&mut *self);
            while let Some(q) = p {
                let data = q.slot().iter().map(|b| q.gpu.get::<u8>(b, 0, b.len())).collect::<anyhow::Result<_>>()?;
                q.sys = Some((data, q.saved_pos, q.saved_ple_prev, ids.clone()));
                q.sys_owner = owner;
                p = q.next.as_deref_mut();
            }
        }
        self.save_state()?;
        let t = self.tail();
        if let Some(h) = t.mtp.as_ref().filter(|_| row > 0) {
            let src = h.eagle.as_ref().map_or(&t.x, |e| &e.cur_g);
            t.gpu.dtod(src, 4 * row * t.row_width(), &h.saved_x, 0, h.saved_x.len())?;
        }
        Ok(())
    }

    /// The buffers `save_state` fills.
    fn slot(&self) -> Vec<&Buf> {
        let mut v: Vec<&Buf> = self.saved.iter().flat_map(|(c, s)| [c, s]).collect();
        v.extend(self.mtp.as_ref().map(|h| &h.saved_x));
        v.extend(self.ple_ring.as_ref().map(|pr| &pr[self.cur].1));
        v.extend(self.qsa.as_ref().map(|q| &q.saved[self.cur]));
        v
    }

    /// The lengths of `slot`'s buffers. A model that has not saved a state yet has no `saved` buffers (`save_state`
    /// allocates them), so they count as `alloc_saved` will size them: a model just loaded then knows that a state
    /// read from a prompt cache file fits it, as it will once `unpark` has made the buffers.
    fn slot_lens(&self) -> Vec<usize> {
        saved_lens(&self.layers).flat_map(|(c, s)| [c, s])
            .chain(self.slot()[2 * self.saved.len()..].iter().map(|b| b.len())).collect()
    }

    /// `save_state`, and keep a host copy of it as the state after `ids` (the system prompt). A slot with a sliding
    /// window stashes nothing, as `snapshot_saved` parks nothing: its K/V rows are not the positions of `ids`.
    pub fn stash(&mut self, ids: &[u32]) -> anyhow::Result<()> {
        self.save_state()?;
        // ponytail: a worker's state has no host copy, so `--rpc` keeps no stash; the saved state is the prompt's.
        if !self.rpc.is_empty() {
            (self.saved_ids, self.saved_owner, self.sys) = (ids.to_vec(), self.owner, None);
            return Ok(());
        }
        if self.windowed(self.cur) {
            crate::detail!("stash: a windowed slot {} keeps no stash", self.cur);
            let mut p = Some(&mut *self);
            while let Some(q) = p { q.sys = None; p = q.next.as_deref_mut(); }
            return Ok(());
        }
        let mut p = Some(&mut *self);
        while let Some(q) = p {
            let data = q.slot().iter().map(|b| q.gpu.get::<u8>(b, 0, b.len())).collect::<anyhow::Result<_>>()?;
            q.saved_ids = ids.to_vec();
            q.sys = Some((data, q.saved_pos, q.saved_ple_prev, q.saved_ids.clone()));
            (q.saved_owner, q.sys_owner) = (q.owner, q.owner);
            p = q.next.as_deref_mut();
        }
        // Also keep it among the parked states: the per-slot stash holds one system prompt, a caller that alternates
        // two would otherwise read each from scratch.
        if let Some(mut pk) = self.snapshot_saved(self.cache_ram)? {
            pk.sys = true;
            self.insert_parked(pk);
        }
        Ok(())
    }

    /// The KV caches of the attention layers (and of the draft head/DFlash) and their QSA pooled keys, whose rows are
    /// positions, each with the positions it holds.
    fn kv_bufs(&self) -> Vec<(&Buf, usize)> {
        let (rows, ctx) = (self.kv_rows(), self.ctx);
        self.layers.iter().map(|l| (l, rows)).chain(self.mtp.as_ref().map(|h| (&h.layer, rows)))
            .flat_map(|(l, n)| match &l.mixer {
                Mixer::Attn { kc, vc, qsa, .. } => [(&kc[self.cur], n), (&vc[self.cur], n)].into_iter().chain(qsa.as_ref().map(|a| (&a.pool[self.cur], ctx))).collect(),
                _ => vec![],
            })
            .chain(self.dflash.iter().flat_map(|df| df.layers.iter().flat_map(|dl| [(&dl.kc[self.cur], ctx), (&dl.vc[self.cur], ctx)])))
            .collect()
    }

    /// Snapshot the current saved GPU state into a host-memory `Parked` record if it fits in `cache_ram`.
    fn snapshot_saved(&self, cap: usize) -> anyhow::Result<Option<Parked>> {
        let n = self.saved_ids.len();
        // A window's rows are not the positions of its ids; a worker's state has no host copy.
        if n == 0 || self.saved_pos != n || self.windowed(self.cur) || !self.rpc.is_empty() {
            crate::detail!("park: nothing to park ({} saved ids at position {}, windowed {})", n, self.saved_pos, self.windowed(self.cur));
            return Ok(None)
        }
        let mut size = 0;
        let mut p = Some(self);
        while let Some(q) = p {
            size += q.kv_bufs().iter().map(|(b, r)| b.len() / r * n).sum::<usize>() + q.slot().iter().map(|b| b.len()).sum::<usize>();
            p = q.next.as_deref();
        }
        if size > cap {
            crate::detail!("park: a {n}-token state needs {size} B, cache_ram is {cap} B: not parked");
            return Ok(None)
        }
        let mut parts = vec![];
        let mut p = Some(self);
        while let Some(q) = p {
            let g = &q.gpu;
            let slot = q.slot().iter().map(|b| g.get::<u8>(b, 0, b.len())).collect::<anyhow::Result<_>>()?;
            let kv = q.kv_bufs().iter().map(|(b, r)| g.get::<u8>(b, 0, b.len() / r * n)).collect::<anyhow::Result<_>>()?;
            parts.push(PartCopy { ple_prev: q.saved_ple_prev, slot, kv });
            p = q.next.as_deref();
        }
        Ok(Some(Parked { ids: self.saved_ids.clone(), owner: self.saved_owner, parts, sys: false }))
    }

    fn insert_parked(&mut self, mut pk: Parked) {
        // A system-prompt state stays when a longer conversation that starts with it is parked. Only a state of the
        // same shape is replaced or shadowed: a state parked with the draft head aside must not drop the one parked
        // with it, which a later text prompt can still use.
        pk.sys |= self.parked.iter().any(|old| old.sys && old.same_shape(&pk) && old.owner == pk.owner && old.ids == pk.ids);
        self.parked.retain(|old| !(old.same_shape(&pk) && old.owner == pk.owner
            && (old.ids == pk.ids || (!old.sys && pk.ids.starts_with(&old.ids)))));
        self.parked.insert(0, pk);
        let (mut dropped, mut total) = (0, self.parked.iter().map(Parked::bytes).sum::<usize>());
        while total > self.cache_ram {
            match self.parked.pop() { Some(p) => { total -= p.bytes(); dropped += 1; } None => break }
        }
        crate::detail!("park: {} states, {total} of {} B, {dropped} evicted", self.parked.len(), self.cache_ram);
    }

    /// The saved state is a kept reply and the stash holds the history before it (as `save_slot` tests).
    pub(super) fn reply_on_stash(&self) -> bool {
        self.reply_kept && self.sys.as_ref().is_some_and(|s| self.sys_owner == self.saved_owner
            && s.3.len() < self.saved_ids.len() && self.saved_ids.starts_with(&s.3))
    }

    /// Copy the saved state to host memory, so a later request that continues it can take it back (`unpark`); the
    /// least recently parked states go when they exceed `cache_ram`.
    fn park(&mut self) -> anyhow::Result<()> {
        if let Some(pk) = self.snapshot_saved(self.cache_ram)? {
            self.insert_parked(pk);
            if self.prompt_cache_path.is_some() {
                if let Err(e) = self.save_prompt_cache() {
                    crate::say!("warning: could not save prompt cache: {e:#}");
                }
            }
        }
        Ok(())
    }

    /// Snapshot the current saved state into `parked` and persist to `prompt_cache_path` (Warm Start).
    pub fn sync_saved_to_prompt_cache(&mut self) -> anyhow::Result<()> {
        let Some(path) = &self.prompt_cache_path else { return Ok(()) };
        if self.tail().drafts_off.is_some() { return Ok(()) }
        if !self.saved_ids.is_empty()
            && path.exists()
            && self.parked.iter().take(2).any(|pk| pk.owner == self.saved_owner && pk.ids == self.saved_ids)
        {
            return Ok(());
        }
        if let Some(pk) = self.snapshot_saved(self.cache_ram)? {
            // A kept reply supersedes the state at the end of its history (`insert_parked` drops a state the new one
            // continues), but a next turn that renders the reply differently (reasoning dropped) continues only that
            // history: in memory the stash serves it, so the file keeps it too, as `save_slot` does. Parked after
            // the reply, so the reply does not drop it. Only when `cache_ram` holds both: the stash is parked last,
            // so it would push the reply out, and the reply is the state a turn that keeps it continues.
            let stash = self.stash_parked(&pk)?.filter(|st| st.bytes() + pk.bytes() <= self.cache_ram);
            self.insert_parked(pk);
            if let Some(st) = stash { self.insert_parked(st); }
            self.save_prompt_cache()?;
        }
        Ok(())
    }

    fn prompt_cache_fingerprint(&self) -> u64 {
        let mut dims = vec![
            self.m.cfg.n_layer as u64, self.m.cfg.n_embd as u64, self.m.cfg.n_vocab as u64,
            self.m.cfg.n_head as u64, self.m.cfg.n_head_kv as u64, self.m.cfg.head_dim as u64,
            self.m.cfg.ssm_d_inner as u64, self.m.cfg.ssm_d_state as u64,
        ];
        if let Some(q) = &self.qsa { dims.push(q.ring[0].len() as u64); }
        let mut widths = Vec::new();
        let mut p = Some(self);
        while let Some(q) = p {
            dims.push(q.layers.len() as u64);
            let kv = q.kv_bufs();
            widths.push(kv.len());
            for (b, r) in kv { widths.push(b.len() / r); }
            p = q.next.as_deref();
        }
        let g = &self.m.w.g;
        let kv_k = std::env::var("STRATA_KV_K").unwrap_or_else(|_| std::env::var("STRATA_KV").unwrap_or_default());
        let kv_v = std::env::var("STRATA_KV_V").unwrap_or_else(|_| std::env::var("STRATA_KV").unwrap_or_default());
        prompt_cache_fingerprint_from(
            self.prompt_cache_identity, self.ctx, &kv_k, &kv_v, &dims, &widths,
            prompt_cache_gguf_digest(g), prompt_cache_sidecar_digest(g),
        )
    }

    /// Save up to 4 most recent `Parked` states to `self.prompt_cache_path` atomically.
    pub fn save_prompt_cache(&self) -> anyhow::Result<()> {
        let Some(path) = &self.prompt_cache_path else { return Ok(()) };
        if self.parked.is_empty() { return Ok(()) }
        self.write_states(path, &self.parked.iter().take(4).collect::<Vec<_>>())
    }

    /// Write `entries` to `path` (a temporary file renamed over it), in the format `read_states` reads.
    fn write_states(&self, path: &std::path::Path, entries: &[&Parked]) -> anyhow::Result<()> {
        use std::io::Write;
        if let Some(parent) = path.parent() && !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
        let mut tmp = path.as_os_str().to_os_string();
        tmp.push(".tmp");
        let tmp = std::path::PathBuf::from(tmp);
        let f = std::fs::File::create(&tmp)?;
        let mut w = std::io::BufWriter::with_capacity(8 << 20, f);
        w.write_all(b"STRATAPC")?;
        w.write_all(&2u32.to_le_bytes())?;
        w.write_all(&self.prompt_cache_fingerprint().to_le_bytes())?;
        w.write_all(&(entries.len() as u32).to_le_bytes())?;
        prompt_cache_write_entries(&mut w, entries)?;
        w.flush()?;
        drop(w);
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    fn reserve_prompt_cache_headroom(&mut self, max_toks: usize) -> anyhow::Result<bool> {
        let (free, _) = self.gpu.mem_info()?;
        let saved: usize = saved_lens(&self.layers).map(|(c, s)| c + s).sum();
        let mut kv_grow = 0;
        if let Some(&cap) = self.kv_cap.get(self.cur) {
            let rows = max_toks.saturating_sub(self.kv_drop.get(self.cur).copied().unwrap_or(0));
            let new = rows.max(2 * cap).next_multiple_of(self.kv0).min(self.ctx);
            if new > cap {
                for l in &self.layers {
                    if let Mixer::Attn { kc, vc, .. } = &l.mixer {
                        kv_grow += kv_replacement_bytes(kc[self.cur].len(), cap, new)
                            + kv_replacement_bytes(vc[self.cur].len(), cap, new);
                    }
                }
            }
        }
        let cost = saved + kv_grow;
        let orig = self.vram_margin;
        let (target, short) = prompt_cache_headroom(orig, free, cost);
        self.vram_margin = target;
        if short > 0 {
            self.gpu.sync_freed()?;
            let cache = self.cache.as_mut().unwrap();
            let budget = cache.slot_bytes_total().saturating_sub(short);
            if cache.resize(self.m, &*self.gpu, budget)? {
                self.gpu.graph_clear()?;
                self.gpu.sync_freed()?;
            }
        }
        Ok(self.gpu.mem_info()?.0 >= orig / 2 + cost + PROMPT_CACHE_VRAM_SLACK)
    }

    fn reserve_prompt_cache_vram(&mut self) {
        if self.prompt_cache_vram_reserved { return }
        self.prompt_cache_vram_reserved = true;
        if !crate::backend::margin_floor() { return }
        let max_toks = self.parked.iter().map(|p| p.ids.len()).max().unwrap_or(0);
        let mut ok = true;
        let mut part = Some(&mut *self);
        while let Some(q) = part {
            if q.cache.is_some() {
                match q.reserve_prompt_cache_headroom(max_toks) {
                    Ok(fits) => ok &= fits,
                    Err(e) => { crate::say!("warning: prompt cache VRAM headroom: {e:#}"); ok = false; }
                }
            }
            part = q.next.as_deref_mut();
        }
        if !ok {
            crate::say!("warning: prompt cache states dropped: not enough VRAM headroom to restore them with --vram-margin intact");
            self.parked.clear();
        }
    }

    /// Enable Warm Start persistence at `path` and load any existing compatible states into `self.parked`.
    pub fn load_prompt_cache(&mut self, path: &std::path::Path) -> anyhow::Result<()> {
        ensure!(self.rpc.is_empty(), "--prompt-cache does not work with --rpc");
        ensure!(!path.as_os_str().is_empty(), "prompt cache path is empty");
        ensure!(!path.is_dir(), "{}: is a directory", path.display());
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
            && parent.exists()
            && !parent.is_dir()
        {
            bail!("{}: parent path {} is not a directory", path.display(), parent.display());
        }
        if !path.exists() {
            self.prompt_cache_path = Some(path.to_path_buf());
            return Ok(());
        }
        let loaded = self.read_states(path)?;
        self.prompt_cache_path = Some(path.to_path_buf());
        let mut total_toks = 0usize;
        let mut total_bytes = 0usize;
        for pk in loaded.into_iter().rev() {
            total_toks += pk.ids.len();
            total_bytes += pk.bytes();
            self.insert_parked(pk);
        }
        if !self.parked.is_empty() {
            self.reserve_prompt_cache_vram();
        }
        if !self.parked.is_empty() {
            crate::say!(
                "warm start: loaded {} cached prefix state(s) ({total_toks} tokens, {:.1} MB) from {}",
                self.parked.len(),
                total_bytes as f64 / 1048576.0,
                path.display()
            );
        }
        Ok(())
    }

    /// The states in a file of `write_states`; refused when this model's layout (or `--kv`) differs.
    fn read_states(&self, path: &std::path::Path) -> anyhow::Result<Vec<Parked>> {
        self.read_states_from(path).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))
    }

    fn read_states_from(&self, path: &std::path::Path) -> anyhow::Result<Vec<Parked>> {
        use std::io::Read;
        let f = std::fs::File::open(path)?;
        let file_len = f.metadata()?.len() as usize;
        let mut r = std::io::BufReader::with_capacity(8 << 20, f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        ensure!(&magic == b"STRATAPC", "not a prompt cache file");
        let mut u4 = [0u8; 4];
        let mut u8b = [0u8; 8];
        r.read_exact(&mut u4)?;
        let ver = u32::from_le_bytes(u4);
        ensure!(ver == 2, "unsupported prompt cache version {ver}");
        r.read_exact(&mut u8b)?;
        let fp = u64::from_le_bytes(u8b);
        let expected_fp = self.prompt_cache_fingerprint();
        ensure!(fp == expected_fp, "prompt cache fingerprint mismatch (model, sidecar, --kv or --ctx changed)");
        r.read_exact(&mut u4)?;
        let n_entries = u32::from_le_bytes(u4) as usize;
        let n_parts_expected = self.parts().count();
        prompt_cache_read_entries(&mut r, n_entries, file_len, n_parts_expected, self.ctx)
    }

    /// The stash that `pk` (a snapshot of the saved state) continues, the history before a kept reply, as a parked
    /// state of its own: its KV rows are `pk`'s first ones. None when the saved state does not continue the stash.
    /// ponytail: a second state with its KV rows again; a stash-only record would be smaller.
    fn stash_parked(&self, pk: &Parked) -> anyhow::Result<Option<Parked>> {
        let Some(s) = self.sys.as_ref().filter(|s| self.sys_owner == self.saved_owner && s.3.len() < pk.ids.len() && pk.ids.starts_with(&s.3))
            else { return Ok(None) };
        let n = s.3.len();
        let (mut parts, mut p) = (vec![], Some(self));
        while let Some(q) = p {
            let s = q.sys.as_ref().context("stash missing in a part")?;
            let kv = pk.parts[parts.len()].kv.iter().zip(q.kv_bufs()).map(|(d, (b, r))| d[..b.len() / r * n].to_vec()).collect();
            parts.push(PartCopy { ple_prev: s.2, slot: s.0.clone(), kv });
            p = q.next.as_deref();
        }
        Ok(Some(Parked { ids: s.3.clone(), owner: pk.owner, parts, sys: false }))
    }

    /// Write slot `s`'s saved state (its cached prompt) to `path` (`serve --slot-save-path`); returns its tokens and
    /// the file size.
    pub fn save_slot(&mut self, s: usize, path: &std::path::Path) -> anyhow::Result<(usize, u64)> {
        ensure!(self.rpc.is_empty(), "saving a slot does not work with --rpc");
        ensure!(s < self.slots().max(1), "no slot {s}");
        self.use_slot(s);
        let pk = self.snapshot_saved(usize::MAX)?.context("the slot holds no cached prompt")?;
        // The stash the saved state continues (the history before a kept reply) goes too, so a restored slot can
        // also answer that history again (a regenerate).
        let stash = self.stash_parked(&pk)?;
        self.write_states(path, &[Some(&pk), stash.as_ref()].into_iter().flatten().collect::<Vec<_>>())?;
        Ok((pk.ids.len(), std::fs::metadata(path)?.len()))
    }

    /// Make the state in `path` (`save_slot`) slot `s`'s saved state, owned by `owner`: the next prompt that
    /// continues it starts from there. Returns its tokens.
    pub fn restore_slot(&mut self, s: usize, path: &std::path::Path, owner: u64) -> anyhow::Result<usize> {
        ensure!(self.rpc.is_empty(), "restoring a slot does not work with --rpc");
        ensure!(s < self.slots().max(1), "no slot {s}");
        let mut states = self.read_states(path)?.into_iter();
        let mut pk = states.next().context("no saved state in the file")?;
        self.use_slot(s);
        pk.owner = owner;
        let n = pk.ids.len();
        self.parked.insert(0, pk);
        if let Err(e) = self.unpark(0) { self.reset()?; return Err(e); }
        // The history the saved state continues (`save_slot`) becomes the stash: its KV rows are in place. An
        // older stash is gone with the KV rows it named.
        let mut q = Some(&mut *self);
        while let Some(m) = q { m.sys = None; q = m.next.as_deref_mut(); }
        if let Some(st) = states.next().filter(|st| st.ids.len() < n && self.saved_ids.starts_with(&st.ids) && st.parts.len() == self.parts().count()) {
            let mut q = Some(&mut *self);
            for c in st.parts {
                let Some(m) = q else { break };
                (m.sys, m.sys_owner) = (Some((c.slot, st.ids.len(), c.ple_prev, st.ids.clone())), owner);
                q = m.next.as_deref_mut();
            }
        }
        Ok(n)
    }

    /// Forget slot `s`'s cached prompt; returns its tokens.
    pub fn erase_slot(&mut self, s: usize) -> anyhow::Result<usize> {
        ensure!(s < self.slots().max(1), "no slot {s}");
        self.use_slot(s);
        let n = self.saved_ids.len();
        self.reset()?;
        Ok(n)
    }

    /// Make parked state `i` the saved state and return to it; the saved state is parked in its place.
    fn unpark(&mut self, i: usize) -> anyhow::Result<()> {
        let p = self.parked.remove(i);
        // As `cache_begin`: park the history before a kept reply, not the reply.
        if self.reply_on_stash() { self.unstash()?; }
        self.park()?;
        self.kv_need(self.cur, p.ids.len())?;
        // A slot that never saved has no buffers to take the state yet.
        if self.saved.is_empty() { self.save_state()?; }
        // A state read from a file must fit the buffers it goes to.
        ensure!(self.parts_fit(&p.parts, p.ids.len()), "saved state does not fit this model's buffers");
        let mut q = Some(&mut *self);
        for c in p.parts {
            let Some(m) = q else { break };
            for (b, d) in m.slot().iter().zip(&c.slot) { m.gpu.put(d, b, 0)?; }
            for ((b, _), d) in m.kv_bufs().iter().zip(&c.kv) { m.gpu.put(d, b, 0)?; }
            (m.saved_pos, m.saved_ple_prev, m.saved_ids, m.saved_owner) = (p.ids.len(), c.ple_prev, p.ids.clone(), p.owner);
            q = m.next.as_deref_mut();
        }
        self.reply_kept = false;
        self.restore_state()
    }

    /// Return to the state of the last `stash`, which also becomes the saved state.
    pub fn unstash(&mut self) -> anyhow::Result<()> {
        let mut p = Some(&mut *self);
        while let Some(q) = p {
            let s = q.sys.as_ref().ok_or_else(|| anyhow::anyhow!("unstash without stash"))?;
            for (b, d) in q.slot().iter().zip(&s.0) { q.gpu.put(d, b, 0)?; }
            (q.saved_pos, q.saved_ple_prev, q.saved_ids, q.saved_owner) = (s.1, s.2, s.3.clone(), q.sys_owner);
            p = q.next.as_deref_mut();
        }
        self.reply_kept = false;
        self.restore_state()
    }

    /// Whether the model has recurrent layers, on this part or not: every part, and an `rpc-worker`, then takes
    /// the same rollback path.
    fn has_delta(&self) -> bool {
        self.m.cfg.layers.contains(&LayerKind::Delta)
    }

    /// Keep only the first `keep` tokens of the last `verify`, which started at position `start` (1 <= keep <= `k`):
    /// recurrent states come from the snapshots it wrote, KV entries past them are dropped by rewinding `pos`.
    pub fn rollback(&mut self, start: usize, keep: usize) -> anyhow::Result<()> {
        // The PLE n-gram context goes back to the kept tokens. Its ring and the QSA ring are indexed by position
        // with more rows than a verify writes, so the rows a later token reads are still the kept ones.
        if self.ple_ring.is_some() {
            self.ple_prev = self.ple_undo.0;
            // Only the two token IDs are state. Re-reading the table here can fault 16 pages per kept token.
            for &t in self.ple_undo.1.iter().take(keep) {
                self.ple_prev = [i64::from(t), self.ple_prev[0]];
            }
        }
        if let Some(df) = self.dflash.as_mut() {
            df.pend_ctx = keep;
        }
        if !self.has_delta() {
            ensure!((1..=self.tmax()).contains(&keep) && start + keep <= self.pos, "rollback: keep {keep} of verify at {start}");
            self.pos = start + keep;
            self.rpc_rollback(start, keep)?;
            if let Some(n) = self.next.as_mut() { n.rollback(start, keep)?; }
            return Ok(());
        }
        let nsnap = self.nsnap;
        if !(1..=nsnap).contains(&keep) || start + keep > self.pos { bail!("rollback: keep {keep} of verify at {start}"); }
        if self.layers.iter().any(|l| matches!(l.mixer, Mixer::Delta { .. })) {
            let g = &self.gpu;
            let stride = g.delta_snap_stride().max(1);
            let c = &self.m.cfg;
            let (dk, nk, nv) = (c.ssm_d_state, c.ssm_n_group, c.ssm_dt_rank);
            let (dv, channels) = (c.ssm_dv(), c.ssm_d_inner + 2 * nk * dk);
            let scale = 1.0 / (dk as f32).sqrt();
            let cp_tok = ((keep - 1) / stride) * stride;
            let cp_slot = cp_tok / stride;
            let rem = (keep - 1) - cp_tok;
            let mut do_rollback = || -> anyhow::Result<()> {
                g.batch(&mut || {
                    for l in &self.layers {
                        if let Mixer::Delta { conv, s, snap: Some((sc, ss, ..)), .. } = &l.mixer {
                            let (conv, s) = (&conv[self.cur], &s[self.cur]);
                            // Conv snapshots are kept for every verify position; DeltaNet state snapshots are strided every `stride`.
                            let (nc, ns) = (conv.len(), s.len());
                            g.dtod(sc, (keep - 1) * nc, conv, 0, nc)?;
                            g.dtod(ss, cp_slot * ns, s, 0, ns)?;
                        }
                    }
                    Ok(())
                })?;
                if rem > 0 {
                    let t0 = cp_tok + 1;
                    g.batch(&mut || {
                        for l in &self.layers {
                            if let Mixer::Delta { s, dt_bias, a, snap: Some((_, _, y_s, b_s, g_s)), .. } = &l.mixer {
                                g.deltanet(
                                    y_s.addr() + 4 * (t0 * channels) as u64, s[self.cur].addr(),
                                    b_s.addr() + 4 * (t0 * nv) as u64, g_s.addr() + 4 * (t0 * nv) as u64,
                                    dt_bias.ptr, a.ptr, 0,
                                    nk, nv, c.k_interleave, dk, dv, scale, rem, channels, 0, 0,
                                )?;
                            }
                        }
                        Ok(())
                    })?;
                }
                Ok(())
            };
            if !self.lora_host {
                let key = 0x2FC0_0000_0000_0000u64 | self.graph_tag | (keep as u64) | ((self.cur as u64) << 16) | ((self.first as u64) << 24);
                g.graph(key, &mut do_rollback)?;
            } else {
                do_rollback()?;
            }
        }
        self.pos = start + keep;
        self.rpc_rollback(start, keep)?;
        if let Some(n) = self.next.as_mut() { n.rollback(start, keep)?; }
        Ok(())
    }

    fn rpc_rollback(&mut self, start: usize, keep: usize) -> anyhow::Result<()> {
        for r in &mut self.rpc { r.send(rpc::ROLLBACK, &rpc::Body::new().u64(start as u64).u64(keep as u64).0)?; }
        Ok(())
    }

    /// Keep the first `keep` tokens (`1 <= keep < toks.len()`) of a `verify` that started at `start`.
    /// Pure-attention models only rewind `pos`; DeltaNet models restore up to `SNAP_MAX` snapshots and replay any remainder.
    pub fn rollback_tokens(&mut self, start: usize, keep: usize, toks: &[u32]) -> anyhow::Result<()> {
        if let Some(df) = self.dflash.as_mut() {
            df.pend_ctx = keep;
        }
        if !self.has_delta() {
            return self.rollback(start, keep);
        }
        let nsnap = self.nsnap;
        if keep <= nsnap {
            return self.rollback(start, keep);
        }
        self.rollback(start, nsnap)?;
        let rem = &toks[nsnap..keep];
        self.verify_run(rem)?;
        let t = self.tail();
        let _ = t.finish(rem.len(), gq_min(self.pos, rem.len()), None)?;
        t.gpu.sync()?;
        self.after_forward(rem.len())
    }

    /// Return to the state of the last `save_state`.
    pub fn restore_state(&mut self) -> anyhow::Result<()> {
        let g = &self.gpu;
        let mut it = self.saved.iter();
        for l in &self.layers {
            if let Mixer::Delta { conv, s, .. } = &l.mixer {
                let (conv, s) = (&conv[self.cur], &s[self.cur]);
                let (bc, bs) = it.next().ok_or_else(|| anyhow::anyhow!("restore_state without save_state"))?;
                g.dtod(bc, 0, conv, 0, conv.len())?;
                g.dtod(bs, 0, s, 0, s.len())?;
            }
        }
        self.pos = self.saved_pos;
        if let Some(pr) = &self.ple_ring { let (r, sr) = &pr[self.cur]; g.dtod(sr, 0, r, 0, r.len())?; }
        if let Some(q) = &self.qsa { let (r, sr) = (&q.ring[self.cur], &q.saved[self.cur]); g.dtod(sr, 0, r, 0, r.len())?; }
        self.ple_prev = self.saved_ple_prev;
        // The draft head's entries before the saved position are still the ones its prompt fill wrote (see `mtp_synced`).
        if let Some(h) = self.mtp.as_mut() {
            let dst = h.eagle.as_ref().map_or(&self.x, |e| &e.cur_g);
            g.dtod(&h.saved_x, 0, dst, 0, h.saved_x.len())?;
            h.pos = self.pos.saturating_sub(1);
            h.pend.clear();
            h.adapt_window = 0x0FFF;
            h.adapt_skip = 0;
        }
        if let Some(df) = self.dflash.as_mut() {
            df.pos = self.pos;
            df.pend_ctx = 0;
        }
        for r in &mut self.rpc { r.send(rpc::RESTORE_STATE, &[])?; }
        if let Some(n) = self.next.as_mut() { n.restore_state()?; }
        Ok(())
    }

    /// Whether the draft head holds an entry for each token after the first (it is one entry behind the main model):
    /// prefill then extends it with the prompt, so its drafts see the whole context.
    fn mtp_synced(&self) -> bool { let t = self.tail(); t.mtp.as_ref().is_some_and(|h| h.pend.is_empty() && h.pos + 1 == t.pos.max(1)) }

    /// Whether the QSA rows of a forward of `nt` tokens select with the backend's multi-block kernels: from
    /// `Backend::qsa_par_min` positions on, counted as the positions the rows reach or the K/V window they select in,
    /// and only once the last row has more than `top` blocks (a dense row would pay the extra launches for nothing).
    /// It changes the launches of the forward, so `run` keys its graph by it. The draft head's layer and `step_rows`
    /// do not ask.
    fn qsa_par(&self, nt: usize) -> bool {
        let kw = self.kv_window().0;
        let n = if kw > 0 { kw } else { self.pos + nt };
        self.qsa.as_ref().is_some_and(|b| n >= self.gpu.qsa_par_min().max(4 * (b.top + 1)))
    }

    /// Run the forward of `nt` tokens as a recorded graph (graph key `nt` and the attention regime), recorded on first use.
    fn run(&self, nt: usize) -> anyhow::Result<()> {
        let gq = gq_min(self.pos, nt);
        if !self.lora_host {
            // The RoPE path (fused, offset positions, M-RoPE) is part of the recorded ops.
            let rope = if self.mrope { 2 } else { (self.rope_offset != 0) as u64 } | (self.windowed(self.cur) as u64) << 2;
            self.gpu.graph(self.graph_tag | nt as u64 | (gq as u32 as u64) << 8 | (self.cur as u64) << 40 | rope << 48 | (self.qsa_par(nt) as u64) << 52 | self.ple_graph_parity(), &mut || self.forward(nt, gq, None))
        } else { self.forward(nt, gq, None) }
    }

    /// Enqueue (or record into a graph) the forward of `nt` tokens; per-token values come from `step_buf`. `from`:
    /// resume at that layer's MoE combine (see `finish`).
    fn forward(&self, nt: usize, gq: i32, from: Option<usize>) -> anyhow::Result<()> {
        // A resume keeps the marks of layers that already ran; a fresh forward starts clean.
        if from.is_none() { self.lora_applied.borrow_mut().clear(); }
        let c = &self.m.cfg;
        let (g, eps, ne, step) = (&self.gpu, c.eps, c.n_embd, self.step_buf.addr());
        let p = |n: &str| self.bufs[n].addr();
        let x = self.x.addr();
        let vg = self.verify_gemm(nt) && self.tree_run.borrow().is_none();
        let mut res = 0;
        // Nothing reads the stacks between layers but the next layer (no EAGLE features, no DFlash taps, no resume).
        self.hc_defer.set(c.hc_n > 0 && from.is_none() && self.dflash.is_none() && self.mtp.as_ref().is_none_or(|h| h.eagle.is_none()));
        let flush = || -> anyhow::Result<()> {
            self.hc_defer.set(false);
            let pend = self.hc_pend.take();
            if pend != 0 { g.hc_write(x, pend, p("inj"), ne, c.hc_n, nt, true)?; }
            Ok(())
        };
        for (i, l) in self.layers.iter().enumerate().skip(from.map_or(0, |il| il - self.first)) {
            let il = self.first + i;
            if from != Some(il) {
                if let Some(eg) = self.mtp.as_ref().and_then(|h| h.eagle.as_ref()) {
                    if let Some(idx) = eg.cfg.extract_layers.iter().position(|&el| el == il) {
                        if res != 0 { g.add(x, res, nt * ne)?; res = 0; }
                        g.batch(&mut || {
                            for r in 0..nt {
                                g.dtod(&self.x, 4 * r * ne, &eg.feat, 4 * (r * 3 + idx) * ne, 4 * ne)?;
                            }
                            Ok(())
                        })?;
                    }
                }
            }
            res = self.layer(il, l, x, step, self.worker.as_ref(), nt, res, gq, from == Some(il), false)?;
            if let Some(df) = &self.dflash {
                if let Some(idx) = df.cfg.target_layer_ids.iter().position(|&tl| tl == il) {
                    if res != 0 { g.add(x, res, nt * ne)?; res = 0; }
                    g.dflash_capture(&self.x, &df.feat, &df.dfg, &df.dfm, ne, c.hc_n, nt, idx, df.cfg.target_layer_ids.len())?;
                }
            }
        }
        flush()?;
        // A part without the head (one before another part, or an `rpc-worker`'s) leaves its rows in `x`.
        if self.output.is_none() { return if res != 0 { g.add(x, res, nt * ne) } else { Ok(()) }; }
        let out_w = self.output.as_ref().unwrap();
        // A dense rotated file's head reads the rotated h ("hr", quantized into "hq").
        let dense = self.hada.as_ref().zip(c.hadamard.as_ref()).filter(|(_, r)| r.dense);
        let out_gemm = vg && self.output_hc.is_none() && out_w.cols % 64 == 0 && dense.is_none();
        match (&self.output_norm, &self.output_hc) {
            (Some(on), _) => {
                let hq = if out_gemm || dense.is_some() { 0 } else { p("hq") };
                g.rms_norm_q(x, ne, on.ptr, p("h"), ne, ne, nt, eps, hq, res)?;
                if let Some((s, r)) = dense {
                    g.hadamard(p("h"), 0, s[0].addr(), 0, p("hr"), ne, r.block, nt)?;
                    g.quant_xq(p("hr"), ne, ne, nt, p("hq"))?;
                }
            }
            (None, Some(hr)) => self.hc_read(hr, x, nt, &self.hc_at(), None)?,
            _ => unreachable!(),
        }
        if let Some(eg) = self.mtp.as_ref().and_then(|h| h.eagle.as_ref()) {
            self.mv(&eg.fc, eg.feat.addr(), 3 * ne, eg.cur_g.addr(), ne, nt)?;
        }
        if let Some(df) = &self.dflash {
            let n_ids = df.cfg.target_layer_ids.len();
            if vg && df.fc.cols % 64 == 0 {
                g.gemm_dense(&df.fc, nt, df.feat.addr(), n_ids * ne, df.x.addr(), ne, 0)?;
            } else {
                self.mv(&df.fc, df.feat.addr(), n_ids * ne, df.x.addr(), ne, nt)?;
            }
            g.rms_norm(df.x.addr(), ne, df.hidden_norm.ptr, df.th.addr(), ne, ne, nt, df.cfg.eps)?;
        }
        if out_gemm {
            g.gemm_dense(out_w, nt, p("h"), ne, self.logits.addr(), c.n_vocab, 0)
        } else {
            g.gemvq(out_w, p(if dense.is_some() { "hr" } else { "h" }), ne, p("hq"), self.logits.addr(), c.n_vocab, nt)
        }
    }

    /// Per-stream RMSNorm of nt stacks (rows of hc * n_embd) at `x` with the hc * n_embd gamma `w` into `out`.
    fn gnorm(&self, x: u64, w: u64, out: u64, nt: usize) -> anyhow::Result<()> {
        let c = &self.m.cfg;
        self.gpu.rms_norm_streams(x, w, out, c.n_embd, c.hc_n, nt, c.eps, 0)
    }

    fn hc_at(&self) -> HcAt {
        let p = |n: &str| self.bufs.get(n).map_or(0, |b| b.addr());
        HcAt { xn: p("xn"), xnq: p("xnq"), lo: p("lo"), hg: p("hg"), inj: p("inj"), h: p("h"), hq: p("hq"), emb: self.ple_input_addr(), pk: p("pk"), pq: p("pq"), pg: p("pg"), pn: p("pn"), pv: p("pv"), gemm: false }
    }

    /// y[t] = W x[t] for t < nt: GEMV, or a dense GEMM for `a.gemm`.
    fn hmv(&self, a: &HcAt, w: &GpuTensor, x: u64, xs: usize, y: u64, ys: usize, nt: usize) -> anyhow::Result<()> {
        if a.gemm { self.gpu.gemm_dense(w, nt, x, xs, y, ys, 0) } else { self.mv(w, x, xs, y, ys, nt) }
    }

    /// Hyper-connection read of the stacks at `r` (see `Model::hc_read`): the mixed vector into `a.h` (and `a.hq`),
    /// the injection weights into `a.inj`.
    /// `pre`: an `hc_write` of (`out`, `clear`) into the stacks to run first, fused with the norm.
    fn hc_read(&self, hr: &HcRead, r: u64, nt: usize, a: &HcAt, pre: Option<(u64, bool)>) -> anyhow::Result<()> {
        let (c, g) = (&self.m.cfg, &self.gpu);
        let (ne, hc, d) = (c.n_embd, c.hc_n, c.hc_n * c.n_embd);
        // The norm also quantizes its output for the down + inject GEMV, where the backend does both in one launch.
        let xq = if !a.gemm && hr.inject.is_some() && g.hc_norm_xq(ne) { a.xnq } else { 0 };
        // Prefill GEMMs on HIP: the norm also leaves xn quantized for the int8 GEMMs (`down`, then `inj` with SAME_X).
        let hip_gemm = a.gemm && g.name() == "hip";
        let mut xq_done = false;
        match pre {
            Some((out, clear)) => {
                let cnt = self.hc_cnt.as_ref().filter(|_| nt <= HC_CNT).map_or(0, |b| b.addr());
                if hip_gemm && cnt == 0 {
                    g.hc_write(r, out, a.inj, ne, hc, nt, clear)?;
                    xq_done = g.rms_norm_streams_q8(r, hr.norm.ptr, a.xn, ne, hc, nt, c.eps)?;
                    if !xq_done { g.rms_norm_streams(r, hr.norm.ptr, a.xn, ne, hc, nt, c.eps, 0)?; }
                } else {
                    g.hc_write_norm(r, out, a.inj, hr.norm.ptr, a.xn, ne, hc, nt, clear, c.eps, cnt, xq)?
                }
            }
            None => {
                if hip_gemm { xq_done = g.rms_norm_streams_q8(r, hr.norm.ptr, a.xn, ne, hc, nt, c.eps)?; }
                if !xq_done { g.rms_norm_streams(r, hr.norm.ptr, a.xn, ne, hc, nt, c.eps, xq)?; }
            }
        }
        let mut silu_done = false;
        match &hr.inject {
            Some(inj) if a.gemm => {
                g.gemm_dense(&hr.down, nt, a.xn, d, a.lo, c.hc_rank, if xq_done { crate::backend::SAME_X } else { 0 })?;
                // a.xn is still the rows `down` quantized: HIP's int8 GEMM keeps them (CUDA's launches stay as they were).
                g.gemm_dense(inj, nt, a.xn, d, a.inj, hc, if g.name() == "hip" { crate::backend::SAME_X } else { 0 })?;
            }
            Some(inj) if g.gemvq2_silu(&hr.down, inj, a.xn, xq, a.lo, a.inj, 1.0 / hc as f32, nt)? => silu_done = true,
            Some(inj) => {
                // Pre-quantize wide multi-token `xn` once into unused `a.hg` (4*nt*d bytes >= 9/8*nt*d bytes)
                // so gemvn runs with 0 dynamic smem instead of re-quantizing across every block.
                let xq = if xq == 0 && nt >= 2 && d >= 4096 && d % 32 == 0
                    && !matches!(hr.down.ty, GgmlType::F32 | GgmlType::BF16 | GgmlType::F8E4M3 | GgmlType::TQ2T | GgmlType::TQK6 | GgmlType::TQK7)
                {
                    g.quant_xq(a.xn, d, d, nt, a.hg)?;
                    a.hg
                } else { xq };
                g.gemvq2(&hr.down, inj, a.xn, d, xq, a.lo, a.inj, nt)?;
            }
            None => self.hmv(a, &hr.down, a.xn, d, a.lo, c.hc_rank, nt)?,
        }
        if !silu_done { g.hc_silu(a.lo, 1.0 / hc as f32, nt * c.hc_rank)?; }
        if a.gemm || !g.hc_up_mix_q(&hr.up, a.lo, a.xn, a.h, ne, hc, nt, a.hq)? {
            // Pre-quantize multi-token `a.lo` once into unused `a.hq` (written on the next line by hc_mix_q)
            // so gemvn skips redundant per-block quantizations and barriers on `hr.up`.
            if !a.gemm && nt >= 2 && a.hq != 0 && c.hc_rank <= ne && c.hc_rank % 32 == 0
                && !matches!(hr.up.ty, GgmlType::F32 | GgmlType::BF16 | GgmlType::F8E4M3 | GgmlType::TQ2T | GgmlType::TQK6 | GgmlType::TQK7)
            {
                g.quant_xq(a.lo, c.hc_rank, c.hc_rank, nt, a.hq)?;
                g.gemvq(&hr.up, a.lo, c.hc_rank, a.hq, a.hg, d, nt)?;
            } else {
                self.hmv(a, &hr.up, a.lo, c.hc_rank, a.hg, d, nt)?;
            }
            g.hc_mix_q(a.xn, a.hg, a.h, ne, hc, nt, a.hq)?;
        }
        Ok(())
    }

    /// The PLE block (see `Model::ple`) on the stacks at `x`, PLE input in `a.emb`.
    fn ple(&self, pl: &Ple, x: u64, step: u64, nt: usize, a: &HcAt) -> anyhow::Result<()> {
        let (c, g) = (&self.m.cfg, &self.gpu);
        let (ne, hc, d) = (c.n_embd, c.hc_n, c.hc_n * c.n_embd);
        self.hmv(a, &pl.key, a.emb, ne, a.xn, d, nt)?;
        self.gnorm(a.xn, pl.norm_key.ptr, a.pk, nt)?;
        self.gnorm(x, pl.norm_query.ptr, a.pq, nt)?;
        self.hmv(a, &pl.value, a.emb, ne, a.pv, ne, nt)?;
        g.ple_gate(a.pk, a.pq, a.pv, a.pg, ne, hc, nt)?;
        self.gnorm(a.pg, pl.norm_conv.ptr, a.pn, nt)?;
        let ring = self.ple_ring.as_ref().unwrap();
        if self.rows.is_empty() { return g.ple_conv(x, a.pg, a.pn, pl.conv.ptr, ring[self.cur].0.addr(), step, d, nt); }
        // `step_rows`: each row convolves over its own slot's ring.
        for (r, &(sl, _)) in self.rows.iter().enumerate() {
            let o = (4 * r * d) as u64;
            g.ple_conv(x + o, a.pg + o, a.pn + o, pl.conv.ptr, ring[sl].0.addr(), step + 8 * r as u64, d, 1)?;
        }
        Ok(())
    }

    /// y[t] = W x[t] for t < nt (strides in floats).
    fn mv(&self, w: &GpuTensor, x: u64, xs: usize, y: u64, ys: usize, nt: usize) -> anyhow::Result<()> {
        if nt == 1 { self.gpu.gemv(w, x, y) } else { self.gpu.gemvn(w, x, xs, y, ys, nt) }
    }

    /// Last hidden state (before output_norm; the stack with hyper-connections) of the last `step`.
    pub fn hidden(&self) -> anyhow::Result<Vec<f32>> { let t = self.tail(); t.gpu.get::<f32>(&t.x, 0, self.row_width()) }

    /// MTP draft: logits for the token after `token`, from hidden state `row` of the last `step` or `verify` (the
    /// position that predicted `token`). Mirrors `Model::mtp_step`; the draft head keeps its own position and KV cache.
    pub fn mtp_draft(&mut self, token: u32, row: usize) -> anyhow::Result<Vec<f32>> {
        self.mtp_run_inner(&[token], self.row_ptr(row), true, false)?;
        let t = self.tail();
        Ok(t.gpu.get::<f32>(&t.logits, 0, self.m.cfg.n_vocab)?)
    }

    /// Live middle-drafter hook: run the existing MTP head at tree-node prefix `prefix` for `token` using target
    /// hidden row `hidden_row`, and register its scored top-k candidates into the unified SoloSpec middle adapter for
    /// TreeGraft grafting (MTP logits path). Preserves linear MTP behavior; callers in tree mode must keep the MTP
    /// head's pending/KV state aligned with committed tokens (the linear `spec_step` path owns that bookkeeping).
    /// Model-specific limit: EAGLE3 heads need the same hook via `SoloSpecMtpAdapter` with extracted features.
    #[allow(clippy::too_many_arguments)]
    pub fn register_tree_mtp_candidates(
        &mut self,
        adapter: &mut crate::solospec::SoloSpecMiddleAdapter,
        prefix: &[u32],
        token: u32,
        hidden_row: usize,
        top_k: usize,
        mask_token: Option<u32>,
        eos: &[u32],
    ) -> anyhow::Result<usize> {
        ensure!(self.tail().mtp.is_some(), "SoloSpec tree middle registration: model has no MTP draft head");
        let logits = self.mtp_draft(token, hidden_row)?;
        adapter.insert_node_logits(prefix, &logits, top_k, mask_token, eos)
            .map_err(|e| anyhow::anyhow!("SoloSpec tree MTP middle candidate registration failed: {e}"))
    }

    pub(super) fn dflash_commit_ctx(&mut self) -> anyhow::Result<()> {
        if self.next.is_some() {
            return self.tail_mut().dflash_commit_ctx();
        }
        let Some(df) = self.dflash.as_ref() else { return Ok(()) };
        if df.pend_ctx == 0 { return Ok(()); }
        let nt = df.pend_ctx;
        let start_pos = df.pos;
        anyhow::ensure!(start_pos + nt <= self.ctx, "dflash KV full ({} + {nt} > {})", start_pos, self.ctx);
        let steps: Vec<i32> = (0..nt).flat_map(|t| [(start_pos + t) as i32, 0]).collect();
        self.gpu.put(&steps, &df.ctx_step, 0)?;
        let key = 0xDFC0_0000_0000_0000u64 | nt as u64 | ((self.cur as u64) << 16);
        if !self.lora_host {
            self.gpu.graph(key, &mut || self.dflash_commit_forward(nt))?;
        } else {
            self.dflash_commit_forward(nt)?;
        }
        let df = self.dflash.as_mut().unwrap();
        df.pos += nt;
        df.pend_ctx = 0;
        Ok(())
    }

    fn dflash_commit_forward(&self, nt: usize) -> anyhow::Result<()> {
        let df = self.dflash.as_ref().unwrap();
        let dc = &df.cfg;
        let g = &self.gpu;
        let (ne, nkv, hd, eps) = (dc.n_embd, dc.n_head_kv, dc.head_dim, dc.eps);
        let kv = nkv * hd;
        let use_gemm = std::env::var_os("STRATA_DFLASH_GEMM").is_some_and(|v| v != "0") && nt >= 8 && df.layers[0].k.cols % 64 == 0;
        let hq = self.bufs["hq"].addr();
        if !use_gemm {
            g.quant_xq(df.th.addr(), ne, ne, nt, hq)?;
        }
        let off = |li: usize| (4 * li * nt * kv) as u64;
        if use_gemm {
            for (li, dl) in df.layers.iter().enumerate() {
                let first_act = if li == 0 { 0 } else { crate::backend::SAME_X };
                let o = off(li);
                g.gemm_dense(&dl.k, nt, df.th.addr(), ne, df.k_ctx.addr() + o, kv, first_act)?;
                g.gemm_dense(&dl.v, nt, df.th.addr(), ne, df.v_ctx.addr() + o, kv, crate::backend::SAME_X)?;
                g.rms_norm_rope_kv(
                    df.k_ctx.addr() + o, hd, dl.kn.ptr, df.k.addr() + o,
                    hd, nt * nkv, eps, nkv, dc.n_rot, df.ctx_step.addr(), dc.rope_base,
                    df.v_ctx.addr() + o, dl.kc[self.cur].addr(), dl.vc[self.cur].addr(),
                )?;
            }
        } else {
            g.batch(&mut || {
                for (li, dl) in df.layers.iter().enumerate() {
                    let o = off(li);
                    g.gemvq2(&dl.k, &dl.v, df.th.addr(), ne, hq, df.k_ctx.addr() + o, df.v_ctx.addr() + o, nt)?;
                }
                Ok(())
            })?;
            g.batch(&mut || {
                for (li, dl) in df.layers.iter().enumerate() {
                    let o = off(li);
                    g.rms_norm_rope_kv(
                        df.k_ctx.addr() + o, hd, dl.kn.ptr, df.k.addr() + o,
                        hd, nt * nkv, eps, nkv, dc.n_rot, df.ctx_step.addr(), dc.rope_base,
                        df.v_ctx.addr() + o, dl.kc[self.cur].addr(), dl.vc[self.cur].addr(),
                    )?;
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    fn dflash_block_forward(&self, b_len: usize, gq_swa: i32, gq_full: i32, greedy: bool) -> anyhow::Result<()> {
        let df = self.dflash.as_ref().unwrap();
        let dc = &df.cfg;
        let c = &self.m.cfg;
        let g = &self.gpu;
        let (ne, nh, nkv, hd, eps) = (dc.n_embd, dc.n_head, dc.n_head_kv, dc.head_dim, dc.eps);
        let kv = nkv * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let use_gemm = std::env::var_os("STRATA_DFLASH_GEMM").is_some_and(|v| v != "0") && b_len >= 8 && df.layers[0].q.cols % 64 == 0;
        let hq = self.bufs["hq"].addr();
        let swa_step = df.step_swa.addr();
        let full_step = df.step_full.addr();
        let mut res = 0u64;

        let conv_prepare = |conv: Option<&DFlashConv>, in_buf: u64, is_gemm: bool, quantize: bool| -> anyhow::Result<u64> {
            let Some(cv) = conv else { return Ok(in_buf); };
            if is_gemm && cv.proj.cols % 64 == 0 {
                g.gemm_dense(&cv.proj, b_len, in_buf, ne, df.conv_dyn.addr(), cv.proj.rows, 0)?;
            } else {
                if is_gemm { g.quant_xq(in_buf, ne, ne, b_len, hq)?; }
                g.gemvq(&cv.proj, in_buf, ne, hq, df.conv_dyn.addr(), cv.proj.rows, b_len)?;
            }
            g.dflash2_conv(in_buf, df.conv_dyn.addr(), cv.base.ptr, df.h2.addr(), ne, dc.conv_group_size, dc.conv_kernel_size, b_len, 0)?;
            if quantize { g.quant_xq(df.h2.addr(), ne, ne, b_len, hq)?; }
            Ok(df.h2.addr())
        };
        let conv_finish = |conv: Option<&DFlashConv>, in_buf: u64| -> anyhow::Result<u64> {
            let Some(cv) = conv else { return Ok(in_buf); };
            g.dflash2_conv(in_buf, df.conv_dyn.addr(), cv.base.ptr, df.h2.addr(), ne, dc.conv_group_size, dc.conv_kernel_size, b_len, 1)?;
            Ok(df.h2.addr())
        };

        for dl in &df.layers {
            if use_gemm {
                g.rms_norm_q(df.x.addr(), ne, dl.attn_norm.ptr, df.h.addr(), ne, ne, b_len, eps, 0, res)?;
                res = 0;
                let q_in = conv_prepare(dl.attn_conv.as_ref(), df.h.addr(), true, false)?;
                g.gemm_dense(&dl.q, b_len, q_in, ne, df.q.addr(), nh * hd, 0)?;
                g.batch(&mut || {
                    g.gemm_dense(&dl.k, b_len, q_in, ne, df.k_ctx.addr(), kv, crate::backend::SAME_X)?;
                    g.gemm_dense(&dl.v, b_len, q_in, ne, df.v_ctx.addr(), kv, crate::backend::SAME_X)
                })?;
            } else {
                g.rms_norm_q(df.x.addr(), ne, dl.attn_norm.ptr, df.h.addr(), ne, ne, b_len, eps, hq, res)?;
                res = 0;
                let q_in = conv_prepare(dl.attn_conv.as_ref(), df.h.addr(), false, true)?;
                g.batch(&mut || {
                    g.gemvq(&dl.q, q_in, ne, hq, df.q.addr(), nh * hd, b_len)?;
                    g.gemvq2(&dl.k, &dl.v, q_in, ne, hq, df.k_ctx.addr(), df.v_ctx.addr(), b_len)
                })?;
            }

            g.rms_norm_rope_qk(
                df.q.addr(), hd, dl.qn.ptr, df.q.addr(), b_len * nh, nh,
                df.k_ctx.addr(), dl.kn.ptr, df.k.addr(), b_len * nkv, nkv,
                hd, eps, dc.n_rot, swa_step, dc.rope_base,
                df.v_ctx.addr(), dl.kc[self.cur].addr(), dl.vc[self.cur].addr(),
            )?;

            let (attn_step, attn_gq, win) = if dl.is_swa && dc.conv_kernel_size == 0 {
                (swa_step, gq_swa, dc.sliding_window)
            } else if dl.is_swa {
                (full_step, gq_full, dc.sliding_window)
            } else {
                (full_step, gq_full, 0)
            };
            g.attn_decode_q(
                df.q.addr(), dl.kc[self.cur].addr(), dl.vc[self.cur].addr(), 0,
                df.att.addr(), df.attp.addr(), attn_step, nh, nkv, hd,
                scale, attn_gq, b_len, 0, 0, 0, 0, win,
            )?;

            if use_gemm && dl.o.cols % 64 == 0 {
                let post_res = if dl.attn_conv.is_some() {
                    g.gemm_dense(&dl.o, b_len, df.att.addr(), nh * hd, self.bufs["mix"].addr(), ne, 0)?;
                    conv_finish(dl.attn_conv.as_ref(), self.bufs["mix"].addr())?
                } else {
                    g.gemm_dense(&dl.o, b_len, df.att.addr(), nh * hd, df.x.addr(), ne, 2)?;
                    0
                };
                g.rms_norm_q(df.x.addr(), ne, dl.post_norm.ptr, df.h.addr(), ne, ne, b_len, eps, 0, post_res)?;
                let m_in = conv_prepare(dl.mlp_conv.as_ref(), df.h.addr(), true, false)?;
                g.gemm_dense(&dl.gate, b_len, m_in, ne, df.ge.addr(), dc.n_ff, 0)?;
                g.gemm_dense(&dl.up, b_len, m_in, ne, df.ge.addr(), dc.n_ff, 1 | crate::backend::SAME_X)?;
                if dl.down.cols % 64 == 0 && dl.mlp_conv.is_none() {
                    g.gemm_dense(&dl.down, b_len, df.ge.addr(), dc.n_ff, df.x.addr(), ne, 2)?;
                } else if dl.down.cols % 64 == 0 {
                    g.gemm_dense(&dl.down, b_len, df.ge.addr(), dc.n_ff, self.bufs["ye"].addr(), ne, 0)?;
                    res = conv_finish(dl.mlp_conv.as_ref(), self.bufs["ye"].addr())?;
                } else {
                    g.quant_xq(df.ge.addr(), dc.n_ff, dc.n_ff, b_len, self.bufs["ffq"].addr())?;
                    g.gemvq(&dl.down, df.ge.addr(), dc.n_ff, self.bufs["ffq"].addr(), self.bufs["ye"].addr(), ne, b_len)?;
                    res = conv_finish(dl.mlp_conv.as_ref(), self.bufs["ye"].addr())?;
                }
            } else {
                let attq = self.bufs["attq"].addr();
                g.quant_xq(df.att.addr(), nh * hd, nh * hd, b_len, attq)?;
                g.gemvq(&dl.o, df.att.addr(), nh * hd, attq, self.bufs["mix"].addr(), ne, b_len)?;
                let post_res = conv_finish(dl.attn_conv.as_ref(), self.bufs["mix"].addr())?;
                g.rms_norm_q(df.x.addr(), ne, dl.post_norm.ptr, df.h.addr(), ne, ne, b_len, eps, hq, post_res)?;
                let m_in = conv_prepare(dl.mlp_conv.as_ref(), df.h.addr(), false, true)?;
                g.batch(&mut || g.gemvq2(&dl.gate, &dl.up, m_in, ne, hq, df.ge.addr(), df.ue.addr(), b_len))?;
                let dq = if dl.down.ty.float_x() || dl.down.has_klsb() {
                    g.swiglu(df.ge.addr(), df.ue.addr(), b_len * dc.n_ff)?;
                    0
                } else {
                    g.swiglu_q(df.ge.addr(), df.ue.addr(), dc.n_ff, b_len, self.bufs["ffq"].addr())?
                };
                g.gemvq(&dl.down, df.ge.addr(), dc.n_ff, dq, self.bufs["ye"].addr(), ne, b_len)?;
                res = conv_finish(dl.mlp_conv.as_ref(), self.bufs["ye"].addr())?;
            }
        }

        let n_draft = b_len - 1;
        // A DSpark draft (markov head present => sample_from_anchor training) puts the first draft token at slot 0
        // (the anchor position) and draft i+1 at mask slot i, so its logits start at row 0; classic DFlash skips the
        // anchor slot and reads the mask slots from row 1. Gate on the markov head, not the raw metadata flag: the
        // flag defaults to true when absent, which classic DFlash files also lack.
        let row_off = if df.markov.is_some() { 0 } else { 4 * ne as u64 };
        let x_draft = df.x.addr() + row_off;
        let res_draft = if res != 0 { res + row_off } else { 0 };
        let out_w = self.output.as_ref().unwrap();
        let use_short = greedy && df.use_short.get() && df.short.is_some();
        let out_gemm = !use_short
            && std::env::var_os("STRATA_DFLASH_GEMM").is_some_and(|v| v != "0")
            && n_draft >= 8
            && out_w.cols % 64 == 0;
        g.rms_norm_q(x_draft, ne, df.norm.ptr, df.h.addr(), ne, ne, n_draft, eps, if out_gemm { 0 } else { hq }, res_draft)?;
        if let Some(sel) = &df.selector {
            if out_gemm {
                g.quant_xq(df.h.addr(), ne, ne, n_draft, hq)?;
            }
            g.gemvq(&sel.hidden_proj, df.h.addr(), ne, hq, sel.h_proj.addr(), sel.rank, n_draft)?;
        }
        if use_short {
            let sl = df.short.as_ref().unwrap();
            g.gemv_rows_n(out_w, df.h.addr(), ne, hq, sl.buf.addr(), sl.ids.len(), self.logits.addr(), n_draft)?;
            if df.selector.is_none() && df.markov.is_none() {
                g.argmax_rows(self.logits.addr(), sl.ids.len(), n_draft, self.amax.addr())?;
            }
        } else if out_gemm {
            g.gemm_dense(out_w, n_draft, df.h.addr(), ne, self.logits.addr(), c.n_vocab, 0)?;
            if greedy && df.selector.is_none() && df.markov.is_none() {
                g.argmax_rows(self.logits.addr(), c.n_vocab, n_draft, self.amax.addr())?;
            }
        } else {
            g.gemvq(out_w, df.h.addr(), ne, hq, self.logits.addr(), c.n_vocab, n_draft)?;
            if greedy && df.selector.is_none() && df.markov.is_none() {
                g.argmax_rows(self.logits.addr(), c.n_vocab, n_draft, self.amax.addr())?;
            }
        }
        Ok(())
    }

    /// Depth the draft lanes may burst to now: the allocated snapshot depth, or the wanted depth while the
    /// lazy allocation has not run yet (`ensure_snap` funds it at the first non-empty draft and the lanes
    /// truncate to what was funded).
    fn snap_cap(&self) -> usize {
        if self.nsnap > 0 { self.nsnap } else if self.snap_failed { 0 } else { self.snap_wanted }
    }

    /// Allocate the DeltaNet verify-snapshot buffers on first use, funded from the VRAM free above a
    /// reserve (half the margin, at least 256 MiB), evicting expert-pool slots for any deficit (the pool
    /// refills with the hottest experts and captured graphs are cleared, as at the other resize sites).
    /// Until this runs, speculation costs no pool slots at all — before, the buffers were allocated with
    /// the layers and the pool fitted around them, so spec-on loads lost ~1 GiB of slots even when the
    /// draft gate never proposed a token. When funding fails entirely, drafting stays disabled
    /// (`snap_failed`) and the lanes fall back to plain steps. Infallible: failures degrade, never abort.
    fn ensure_snap(&mut self) {
        if self.nsnap > 0 || self.snap_failed || self.snap_wanted == 0 || !self.has_delta() { return; }
        let c = &self.m.cfg;
        let (dk, nk, nv) = (c.ssm_d_state, c.ssm_n_group, c.ssm_dt_rank);
        let channels = c.ssm_d_inner + 2 * nk * dk;
        let conv_per = c.ssm_conv.saturating_sub(1) * channels;
        let s_per = c.ssm_d_inner * dk;
        let tmax_c = TMAX * channels;
        let tmax_nv = TMAX * nv;
        let stride = self.gpu.delta_snap_stride().max(1);
        let reserve = (self.vram_margin / 2).max(256 << 20);
        let avail = |gpu: &dyn Backend| gpu.mem_info().map(|(free, _)| free.saturating_sub(reserve)).unwrap_or(0);
        let bytes = |n: usize| self.snap_fixed_bytes + n * self.snap_per_state_bytes;
        let affordable = |gpu: &dyn Backend| {
            if self.snap_per_state_bytes == 0 { 0 } else { avail(gpu).saturating_sub(self.snap_fixed_bytes) / self.snap_per_state_bytes }
        };
        let mut depth = self.snap_wanted.min(affordable(&*self.gpu));
        if depth < self.snap_wanted {
            let deficit = bytes(self.snap_wanted).saturating_sub(avail(&*self.gpu));
            if deficit > 0 {
                if let Some(cache) = self.cache.as_mut() {
                    let cur = cache.slot_bytes_total();
                    if cur > deficit {
                        if let Ok(true) = cache.resize(self.m, &*self.gpu, cur - deficit) {
                            let _ = self.gpu.graph_clear();
                            let _ = self.gpu.sync_freed();
                        }
                    }
                }
            }
            depth = self.snap_wanted.min(affordable(&*self.gpu));
        }
        while depth > 0 {
            let mut ok = true;
            for l in self.layers.iter_mut() {
                if let Mixer::Delta { snap, .. } = &mut l.mixer {
                    let bufs = (|| -> anyhow::Result<_> {
                        Ok(Some((
                            self.gpu.zeros::<f32>(depth * conv_per)?,
                            self.gpu.zeros::<f32>(depth.div_ceil(stride) * s_per)?,
                            self.gpu.zeros::<f32>(tmax_c)?,
                            self.gpu.zeros::<f32>(tmax_nv)?,
                            self.gpu.zeros::<f32>(tmax_nv)?,
                        )))
                    })();
                    match bufs {
                        Ok(v) => *snap = v,
                        Err(_) => { ok = false; break; }
                    }
                }
            }
            if ok {
                self.nsnap = depth;
                if depth < self.snap_wanted {
                    crate::say!("speculate: snapshot buffers fitted at depth {depth} of {} on first draft", self.snap_wanted);
                }
                return;
            }
            for l in self.layers.iter_mut() {
                if let Mixer::Delta { snap, .. } = &mut l.mixer { *snap = None; }
            }
            depth /= 2;
        }
        self.snap_failed = true;
        crate::say!("speculate: snapshot buffers unavailable; drafting disabled (plain steps)");
    }

    /// Parallel block-diffusion speculative step using DFlash: generates `b_len - 1` draft tokens in one forward pass
    /// over `6` DFlash layers, verifies all `b_len` tokens `[t, d_1..]` on the target model in parallel, and
    /// preserves lossless output (`--temp 0` greedy / `--temp > 0` Leviathan residual rejection sampling).
    pub fn dflash_spec_step(&mut self, t: u32, smp: &mut Sampler) -> anyhow::Result<(Vec<u32>, u32, usize)> {
        let cap_delta = if self.has_delta() { self.snap_cap() } else { self.tmax() - 1 };
        let ov = std::env::var("STRATA_DFLASH_BLOCK").ok().and_then(|s| s.parse::<usize>().ok());
        // Acceptance-following draft length (the #154 controller): `STRATA_DFLASH_GATE` replaces the fixed
        // `--mtp` depth (and the block ladder) with a length that ramps on acceptance within the
        // `--mtp` / block-size cap, and pauses drafting after a wholly rejected draft.
        let gate_on = ov.is_none()
            && std::env::var_os("STRATA_DFLASH_GATE").is_some_and(|v| v != "0");
        // Warn once if gate is enabled but --mtp is 0 (gate would never draft)
        if gate_on && self.k == 0 {
            static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                crate::say!("warning: STRATA_DFLASH_GATE=1 requires --mtp > 0; gate will not draft without it");
            }
        }
        let max_k = self.tail().dflash.as_ref().map_or(0, |df| {
            if gate_on {
                let mut g = df.gate.get();
                let d = g.take(dflash_gate_max(self.k, df.cfg.block_size));
                df.gate.set(g);
                d
            } else {
                let blk = match ov {
                    Some(v) => v,
                    None => df.cur_block.get().min(self.k + 1),
                };
                blk.clamp(2, df.cfg.block_size) - 1
            }
        }).min(cap_delta).min(self.tmax() - 1);
        let k_eff = self.ctx.saturating_sub(self.pos + 1).min(max_k);
        self.ensure_snap();
        let k_eff = if self.has_delta() { k_eff.min(self.nsnap) } else { k_eff };
        if k_eff == 0 || self.rope_offset != 0 || self.tail().dflash.is_none() {
            let next = if smp.temp <= 0.0 { self.step_greedy(t)? } else { smp.pick(&self.step(t)?)? as u32 };
            return Ok((vec![t], next, 0));
        }

        self.dflash_commit_ctx()?;
        let start = self.pos;
        let b_len = k_eff + 1;

        let (mask_id, emb_scale, out_mult) = {
            let df = self.tail().dflash.as_ref().unwrap();
            (df.cfg.mask_token_id, df.cfg.input_embedding_scale, df.cfg.output_multiplier)
        };
        let t_emb = self.m.embed(t);
        let mask_emb = self.m.embed(mask_id);
        let mut x_host = Vec::with_capacity(b_len * t_emb.len());
        if (emb_scale - 1.0).abs() < 1e-6 {
            x_host.extend_from_slice(&t_emb);
            for _ in 0..k_eff { x_host.extend_from_slice(&mask_emb); }
        } else {
            for &v in &t_emb { x_host.push(v * emb_scale); }
            for _ in 0..k_eff {
                for &v in &mask_emb { x_host.push(v * emb_scale); }
            }
        }
        let swa_steps: Vec<i32> = (0..b_len).flat_map(|i| [(start + i) as i32, 0]).collect();
        let full_pos = (start + b_len - 1) as i32;
        let full_steps: Vec<i32> = (0..b_len).flat_map(|_| [full_pos, 0]).collect();
        let gq_swa = gq_min(start, b_len);
        let gq_full = gq_min(start + b_len - 1, 1);
        let greedy = smp.temp <= 0.0;
        let use_short = greedy && self.tail().dflash.as_ref().is_some_and(|df| df.use_short.get() && df.short.is_some());

        {
            let tail = self.tail();
            let df = tail.dflash.as_ref().unwrap();
            tail.gpu.put(&x_host, &df.x, 0)?;
            tail.gpu.put(&swa_steps, &df.step_swa, 0)?;
            tail.gpu.put(&full_steps, &df.step_full, 0)?;
            let key = 0xDFB0_0000_0000_0000u64
                | (b_len as u64)
                | ((gq_swa == 0) as u64) << 8
                | ((gq_full == 0) as u64) << 9
                | (u64::from(greedy)) << 10
                | (u64::from(use_short)) << 11
                | ((tail.cur as u64) << 16);
            if !tail.lora_host {
                tail.gpu.graph(key, &mut || tail.dflash_block_forward(b_len, gq_swa, gq_full, greedy))?;
            } else {
                tail.dflash_block_forward(b_len, gq_swa, gq_full, greedy)?;
            }
            // Optional looped multi-step DFlash refinement (`STRATA_DFLASH_STEPS=2..4`): re-anchors the prefix of
            // the diffusion block with Pass-1 predicted embeddings and re-runs the shared 6-layer block drafter.
            // Skipped for DSpark (markov head present) due to different row layout.
            let refine_steps = std::env::var("STRATA_DFLASH_STEPS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1)
                .clamp(1, 4);
            if greedy && refine_steps > 1 && k_eff >= 4 && df.markov.is_none() {
                let ne_df = t_emb.len();
                let short_ids = if use_short { df.short.as_ref().map(|s| s.ids.as_slice()) } else { None };
                for pass in 1..refine_steps {
                    let am_pass = tail.gpu.get::<i32>(&tail.amax, 0, k_eff)?;
                    let anchor = ((k_eff * pass) / refine_steps).clamp(1, k_eff - 1);
                    for i in 0..anchor {
                        let tok_i = short_ids.map_or(am_pass[i] as u32, |ids| ids[am_pass[i] as usize]);
                        let emb_i = self.m.embed(tok_i);
                        let dst = &mut x_host[(i + 1) * ne_df..(i + 2) * ne_df];
                        if (emb_scale - 1.0).abs() < 1e-6 {
                            dst.copy_from_slice(&emb_i);
                        } else {
                            for (d, &v) in dst.iter_mut().zip(&emb_i) {
                                *d = v * emb_scale;
                            }
                        }
                    }
                    tail.gpu.put(&x_host, &df.x, 0)?;
                    if !tail.lora_host {
                        tail.gpu.graph(key, &mut || tail.dflash_block_forward(b_len, gq_swa, gq_full, greedy))?;
                    } else {
                        tail.dflash_block_forward(b_len, gq_swa, gq_full, greedy)?;
                    }
                }
            }
        }

        let n_voc = self.m.cfg.n_vocab;
        let mut toks = Vec::with_capacity(b_len);
        toks.push(t);
        let mut q_dists = Vec::new();
        if let Some(sel) = &self.tail().dflash.as_ref().unwrap().selector {
            let tail = self.tail();
            let short_ids = if use_short { tail.dflash.as_ref().and_then(|d| d.short.as_ref()).map(|s| s.ids.as_slice()) } else { None };
            let row_len = short_ids.map_or(n_voc, |ids| ids.len());
            let k_top = sel.top_k.min(row_len).max(1);
            static CPU_TOPK_FORCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            static TOPK_CHECK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let cpu_topk_force = *CPU_TOPK_FORCE.get_or_init(|| {
                std::env::var_os("STRATA_DFLASH_CPU_TOPK").is_some_and(|v| !v.is_empty() && v != "0")
            });
            let topk_check = *TOPK_CHECK.get_or_init(|| {
                std::env::var_os("STRATA_DFLASH_TOPK_CHECK").is_some_and(|v| !v.is_empty() && v != "0")
            });
            let gpu_topk = if !cpu_topk_force {
                tail.gpu.topk_rows(tail.logits.addr(), row_len, k_eff, k_top)?
            } else {
                None
            };
            let h_proj = tail.gpu.get::<f32>(&sel.h_proj, 0, k_eff * sel.rank)?;
            let (sel_toks, sel_qdists) = if let Some(topk) = gpu_topk
                .filter(|t| t.len() == k_eff * k_top && t.iter().all(|&(idx, _)| (idx as usize) < row_len))
            {
                let res = sel.select_path_topk(t, k_eff, &topk, k_top, short_ids, &h_proj, out_mult, smp)?;
                if topk_check && smp.temp <= 0.0 {
                    let raw_logits = tail.gpu.get::<f32>(&tail.logits, 0, k_eff * row_len)?;
                    let cpu_res = sel.select_path(t, k_eff, &raw_logits, row_len, short_ids, &h_proj, out_mult, smp)?;
                    if res.0 != cpu_res.0 {
                        crate::say!("TOPK_CHECK MISMATCH: gpu={:?} cpu={:?}", res.0, cpu_res.0);
                    }
                }
                res
            } else {
                let raw_logits = tail.gpu.get::<f32>(&tail.logits, 0, k_eff * row_len)?;
                sel.select_path(t, k_eff, &raw_logits, row_len, short_ids, &h_proj, out_mult, smp)?
            };
            toks.extend_from_slice(&sel_toks);
            q_dists = sel_qdists;
        } else if greedy {
            let tail = self.tail();
            let mk = tail.dflash.as_ref().and_then(|d| d.markov.as_ref());
            let short_ids = if use_short { tail.dflash.as_ref().and_then(|d| d.short.as_ref()).map(|s| s.ids.as_slice()) } else { None };
            if let Some(mk) = mk {
                // Confidence-head gating (llama.cpp's --spec-draft-p-min, greedy only): gate each proposed
                // position on sigmoid(conf_proj·[h(i); markov_w1[prev(i)]] + b) and truncate the block below
                // the threshold. h = the draft's normalized hidden rows the logits came from (read back once
                // per step); STRATA_DFLASH_PMIN=0 (default) keeps the gate off.
                let p_min = std::env::var("STRATA_DFLASH_PMIN").ok().and_then(|s| s.parse::<f32>().ok()).unwrap_or(0.0);
                let conf_h = if p_min > 0.0 && mk.conf.is_some() {
                    let df = tail.dflash.as_ref().unwrap();
                    Some(tail.gpu.get::<f32>(&df.h, 0, k_eff * t_emb.len())?)
                } else {
                    None
                };
                let mut prev = t;
                let mut row = vec![0f32; mk.rank];
                for i in 0..k_eff {
                    let rb = mk.w1_ty.row_bytes(mk.rank as u64);
                    let off = prev as usize * rb;
                    crate::quant::dequant_row(mk.w1_ty, &mk.w1_raw[off..off + rb], &mut row);
                    if let (Some(h), Some((cw, cb))) = (conf_h.as_ref(), mk.conf.as_ref()) {
                        let ne_df = t_emb.len();
                        let dot = cw.iter()
                            .zip(h[i * ne_df..(i + 1) * ne_df].iter().chain(row.iter()))
                            .map(|(a, b)| a * b)
                            .sum::<f32>();
                        if 1.0 / (1.0 + (-(dot + cb)).exp()) < p_min {
                            break;
                        }
                    }
                    tail.gpu.put(&row, &mk.w1buf, 0)?;
                    tail.gpu.gemvq(&mk.w2, mk.w1buf.addr(), mk.rank, 0, mk.bias.addr(), n_voc, 1)?;
                    let row_ptr = tail.logits.addr() + (i * n_voc * 4) as u64;
                    tail.gpu.add(row_ptr, mk.bias.addr(), n_voc)?;
                    tail.gpu.argmax_rows(row_ptr, n_voc, 1, mk.amax.addr())?;
                    let idx = tail.gpu.get::<i32>(&mk.amax, 0, 1)?[0] as u32;
                    toks.push(idx);
                    prev = idx;
                }
            } else {
                let am = tail.gpu.get::<i32>(&tail.amax, 0, k_eff)?;
                for x in am {
                    toks.push(short_ids.map_or(x as u32, |ids| ids[x as usize]));
                }
            }
        } else {
                // Sampling path: markov correction is not applied (greedy-only limitation).
                // Rejection sampling still preserves losslessness, but acceptance will be below
                // the author's greedy measurements when --temp > 0 on a DSpark file.
                let tail = self.tail();
                let mut raw = tail.gpu.get::<f32>(&tail.logits, 0, k_eff * n_voc)?;
                if (out_mult - 1.0).abs() > 1e-6 {
                    for v in &mut raw { *v *= out_mult; }
                }
                q_dists.reserve(k_eff);
                for row in raw.chunks_exact(n_voc) {
                    let (d_i, q_i) = smp.draft_dist(row)?;
                    toks.push(d_i);
                    q_dists.push(q_i);
                }
        }

        let k_prop = toks.len() - 1;
        if self.ple_ring.is_some() && self.m.ple_prefetch_enabled() { let _ = self.m.prefetch_ple_sequence(self.ple_prev, &toks); }
        let (n, next) = if greedy {
            self.verify_greedy(&toks, |am| (0..k_prop).take_while(|&i| am[i] == toks[i + 1]).count())?
        } else {
            let l = self.verify(&toks)?;
            let mut n = 0;
            loop {
                if n == k_prop { break (n, smp.pick(&l[n])? as u32); }
                match smp.accept_dist(&l[n], toks[n + 1] as usize, &q_dists[n])? {
                    None => n += 1,
                    Some(x) => break (n, x as u32),
                }
            }
        };

        self.drafts.0 += k_prop;
        self.drafts.1 += n;
        if n < k_prop { self.rollback(start, n + 1)?; }
        if gate_on
            && let Some(df) = &self.tail().dflash
        {
            let cap = dflash_gate_max(self.k, df.cfg.block_size);
            let mut g = df.gate.get();
            g.feedback(k_prop, n, cap);
            df.gate.set(g);
        }
        if !gate_on && ov.is_none()
            && let Some(df) = &self.tail().dflash
        {
            let cur = df.cur_block.get().min(df.cfg.block_size);  // not clamp(8, ..): a block size under 8 would panic
            if df.cfg.block_size == 8 && df.selector.is_some() && self.k > 1 && self.has_offloaded_experts() {
                let (block, streak) = dflash_probe(cur, df.low_streak.get(), n);
                df.cur_block.set(block);
                df.low_streak.set(streak);
            } else if cur <= 8 {
                if n >= 6 || n == k_prop {
                    df.cur_block.set(12.min(df.cfg.block_size));
                }
                df.low_streak.set(0);
            } else if cur <= 12 {
                if n >= 9 || n == k_prop {
                    df.cur_block.set(16.min(df.cfg.block_size));
                    df.low_streak.set(0);
                } else if n <= 4 {
                    let s = df.low_streak.get() + 1;
                    if s >= 2 {
                        df.cur_block.set(8.min(df.cfg.block_size));
                        df.low_streak.set(0);
                    } else {
                        df.low_streak.set(s);
                    }
                } else {
                    df.low_streak.set(0);
                }
            } else if n <= 5 {
                let s = df.low_streak.get() + 1;
                if s >= 2 {
                    df.cur_block.set(12.min(df.cfg.block_size));
                    df.low_streak.set(0);
                } else {
                    df.low_streak.set(s);
                }
            } else {
                df.low_streak.set(0);
            }
        }
        toks.truncate(n + 1);
        Ok((toks, next, n))
    }

    /// Synchronize the standalone external draft model (`ext_draft`) with a fresh or cached prompt `tokens`.
    pub(super) fn ext_draft_sync_prompt(&mut self, tokens: &[u32]) -> anyhow::Result<()> {
        if self.next.is_some() {
            return self.tail_mut().ext_draft_sync_prompt(tokens);
        }
        if tokens.is_empty() {
            if let Some(ed) = self.ext_draft.as_mut() {
                ed.reset()?;
            }
            self.ext_draft_pend.clear();
            return Ok(());
        }
        let prefix = &tokens[..tokens.len() - 1];
        let mut anchor_from = 0usize;
        {
            let Some(ed) = self.ext_draft.as_mut() else { return Ok(()) };
            let saved_len = ed.saved_ids.len();
            if saved_len > 0 && prefix.starts_with(&ed.saved_ids) && ed.saved_pos == saved_len {
                ed.restore_state()?;
                if prefix.len() > saved_len {
                    ed.prefill_with(&prefix[saved_len..], &mut |_| Ok(()))?;
                    ed.saved_ids.extend_from_slice(&prefix[saved_len..]);
                    ed.save_state()?;
                }
                anchor_from = saved_len;
            } else {
                ed.reset()?;
                if !prefix.is_empty() {
                    ed.prefill_with(prefix, &mut |_| Ok(()))?;
                    ed.saved_ids = prefix.to_vec();
                    ed.save_state()?;
                }
            }
        }
        // Bidirectional sync, prompt side: the verifier's prompt rows are exact, so copy them over the draft's own
        // prefill states and catch the draft all the way up (the last prompt token included) instead of leaving it
        // pending. The first burst then drafts from the exact context.
        let to = self.pos;
        if Self::ext_draft_reanchor_enabled()
            && self.ext_draft_reanchor(anchor_from, to).unwrap_or(false) {
            let ed = self.ext_draft.as_mut().unwrap();
            ed.pos = to;
            ed.saved_ids = tokens.to_vec();
            ed.save_state()?;
            self.ext_draft_pend.clear();
            return Ok(());
        }
        self.ext_draft_pend = vec![tokens[tokens.len() - 1]];
        Ok(())
    }

    /// Whether the bidirectional ext-draft re-anchor is requested (`STRATA_EXT_DRAFT_REANCHOR`, default on;
    /// `0`/`false`/`no`/`off`/`none` disables).
    fn ext_draft_reanchor_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| match std::env::var("STRATA_EXT_DRAFT_REANCHOR").as_deref() {
            Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off" | "none"),
            Err(_) => true,
        })
    }

    /// Bidirectional sync, burst side: copy the verifier's exact KV rows `[from..to)` over the standalone draft
    /// model's rows for the same positions, so the next burst drafts from the exact context instead of the draft's
    /// own drifted states (`STRATA_EXT_DRAFT_REANCHOR`, default on). Requires a single device part, a single slot,
    /// plain attention (no DeltaNet/PLE/QSA/MTP/DFlash), no sliding K/V window and no position offset; anything else
    /// disables it for the run with a one-time notice and the caller keeps the legacy pend catch-up. Returns whether
    /// the copy ran.
    fn ext_draft_reanchor(&mut self, from: usize, to: usize) -> anyhow::Result<bool> {
        if to <= from
            || !Self::ext_draft_reanchor_enabled()
            || REANCHOR_DEAD.load(std::sync::atomic::Ordering::Relaxed) {
            return Ok(false);
        }
        if self.next.is_some() {
            return Self::reanchor_give_up("multi-part loads (--device split) are unsupported");
        }
        let mut ed = match self.tail_mut().ext_draft.take() {
            Some(ed) => ed,
            None => return Ok(false),
        };
        let r = Self::ext_draft_reanchor_copy(self, &mut ed, from, to);
        self.tail_mut().ext_draft = Some(ed);
        match r {
            Ok(()) => Ok(true),
            Err(e) => Self::reanchor_give_up(&format!("{e:#}")),
        }
    }

    fn reanchor_give_up(why: &str) -> anyhow::Result<bool> {
        if !REANCHOR_DEAD.swap(true, std::sync::atomic::Ordering::Relaxed) {
            crate::say!("ext-draft re-anchor: disabled for this run ({why}); the draft keeps its own states");
        }
        Ok(false)
    }

    fn ext_draft_reanchor_copy(t: &mut GpuModel, ed: &mut GpuModel, from: usize, to: usize) -> anyhow::Result<()> {
        if t.seqs.len() > 1 || ed.seqs.len() > 1 { bail!("multi-slot (--parallel) is unsupported"); }
        if t.mtp.is_some() || ed.mtp.is_some() || t.dflash.is_some() || ed.dflash.is_some() {
            bail!("MTP/DFlash draft heads are unsupported");
        }
        if t.windowed(t.cur) || ed.windowed(ed.cur) { bail!("sliding K/V windows are unsupported"); }
        if t.rope_offset != 0 || ed.rope_offset != 0 { bail!("position offsets are unsupported"); }
        if t.layers.len() != ed.layers.len() {
            bail!("layer count mismatch ({} vs {})", t.layers.len(), ed.layers.len());
        }
        ed.kv_need(ed.cur, to)?;
        t.kv_need(t.cur, to)?;
        let g = &t.gpu;
        // PLE rings hold per-layer token embeddings keyed by token id, not by hidden state, and the verifier's
        // rollback already undid its rejected rows: the whole ring plus the cursor pair is the exact view.
        match (&t.ple_ring, &ed.ple_ring) {
            (Some(tp), Some(dp)) => {
                let (tring, _) = &tp[t.cur];
                let (dring, _) = &dp[ed.cur];
                anyhow::ensure!(tring.len() == dring.len(), "PLE ring size mismatch ({} vs {})", tring.len(), dring.len());
                g.dtod(tring, 0, dring, 0, tring.len())?;
                ed.ple_prev = t.ple_prev;
            }
            (None, None) => {}
            _ => bail!("PLE ring present on only one side"),
        }
        // QSA selection rings are attention-computed persistent state (`saved` is only its restore twin, score/sel/
        // mask are per-forward scratch): the verifier's post-rollback ring is the exact view for the draft.
        match (&t.qsa, &ed.qsa) {
            (Some(tq), Some(dq)) => {
                let tring = &tq.ring[t.cur];
                let dring = &dq.ring[ed.cur];
                anyhow::ensure!(tring.len() == dring.len(), "QSA ring size mismatch ({} vs {})", tring.len(), dring.len());
                g.dtod(tring, 0, dring, 0, tring.len())?;
            }
            (None, None) => {}
            _ => bail!("QSA ring present on only one side"),
        }
        let rows = to - from;
        for (il, (tl, dl)) in t.layers.iter().zip(ed.layers.iter()).enumerate() {
            match (&tl.mixer, &dl.mixer) {
                (Mixer::Attn { kc: tkc, vc: tvc, .. }, Mixer::Attn { kc: dkc, vc: dvc, .. }) => {
                    let trows = t.kv_rows();
                    let drows = ed.kv_rows();
                    for (bi, (tb, db)) in [(&tkc[t.cur], &dkc[ed.cur]), (&tvc[t.cur], &dvc[ed.cur])].into_iter().enumerate() {
                        let rb = tb.len() / trows.max(1);
                        anyhow::ensure!(rb > 0 && rb == db.len() / drows.max(1), "layer {il} buffer {bi} KV row width mismatch");
                        anyhow::ensure!(to * rb <= tb.len() && to * rb <= db.len(), "layer {il} buffer {bi} holds fewer than {to} rows");
                        g.dtod(tb, from * rb, db, from * rb, rows * rb)?;
                    }
                }
                // DeltaNet layers carry a recurrent conv/state pair instead of per-position rows: the whole state
                // after `to` tokens is position-free, so the verifier's exact state replaces the draft's outright.
                (Mixer::Delta { conv: tconv, s: ts, .. }, Mixer::Delta { conv: dconv, s: ds, .. }) => {
                    let (tc, tsv) = (&tconv[t.cur], &ts[t.cur]);
                    let (dc, dsv) = (&dconv[ed.cur], &ds[ed.cur]);
                    anyhow::ensure!(tc.len() == dc.len() && tsv.len() == dsv.len(), "layer {il} Delta state size mismatch");
                    g.dtod(tc, 0, dc, 0, tc.len())?;
                    g.dtod(tsv, 0, dsv, 0, tsv.len())?;
                }
                _ => bail!("layer {il} mixer mismatch between target and draft"),
            }
        }
        Ok(())
    }

    /// Speculative decode using a standalone external causal LM draft model (`--draft-model <model.gguf>`,
    /// e.g. `nvidia/Qwen3.5-4B-Qwen3.8-27B-Draft`). Preserves exact lossless output for both `--temp 0` (greedy)
    /// and `--temp > 0` (Leviathan residual rejection sampling).
    /// LoopMax-style parallel block draft: correct the N-gram seed and extend it toward the draft cap with batched
    /// passes of the draft model over its own block (Jacobi rounds). The passes are proposal-only — the draft's state
    /// is rewound to the anchor afterwards and the exact verify stays the only arbiter — so they cannot change the
    /// output, only how much the verify gets to accept per pass. `STRATA_EXT_BLOCK` sets the round count (0: off, the
    /// default); `STRATA_EXT_BLOCK_SEED=keep` never overwrites the seed's own positions, only appends.
    fn ext_block_extend(&mut self, toks: &mut Vec<u32>, greedy: bool) -> anyhow::Result<()> {
        let dbg = std::env::var_os("STRATA_EXT_BLOCK_DEBUG").is_some();
        let rounds = std::env::var("STRATA_EXT_BLOCK").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
        if rounds == 0 || !greedy || self.rope_offset != 0 || REANCHOR_DEAD.load(std::sync::atomic::Ordering::Relaxed)
            || !GpuModel::ext_draft_reanchor_enabled() {
            if dbg { crate::say!("ext_block: off rounds={rounds} greedy={greedy} rope={} dead={} en={}", self.rope_offset, REANCHOR_DEAD.load(std::sync::atomic::Ordering::Relaxed), GpuModel::ext_draft_reanchor_enabled()); }
            return Ok(());
        }
        let keep_seed = std::env::var("STRATA_EXT_BLOCK_SEED").is_ok_and(|v| v == "keep");
        {
            let tail = self.tail();
            let Some(ed) = tail.ext_draft.as_ref() else { return Ok(()); };
            // The draft must sit at the verifier's exact anchor for its rows to mean anything; the re-anchor
            // maintenance guarantees that, and anything that drifted skips the extension.
            if ed.pos != self.pos || ed.rope_offset != 0 {
                if dbg { crate::say!("ext_block: drift ed.pos={} self.pos={}", ed.pos, self.pos); }
                return Ok(());
            }
        }
        let ngram_cap = self.ngram.as_ref().map_or(0, |ng| ngram_draft_cap(&ng.cfg));
        let cap = spec_draft_cap(self.k, ngram_cap, self.has_delta(), self.snap_cap(), self.tmax());
        let cap = self.ctx.saturating_sub(self.pos + 1).min(cap).min(self.tmax() - 1);
        let cap = cap.min(self.tail().ext_draft.as_ref().unwrap().tmax() - 1);
        if cap == 0 || toks.len() >= cap + 1 {
            if dbg { crate::say!("ext_block: no room cap={cap} len={}", toks.len()); }
            return Ok(());
        }
        self.tail_mut().ext_draft.as_mut().unwrap().save_state()?;
        let mut block = std::mem::take(toks);
        let mut am: Vec<u32> = Vec::new();
        for r in 0..rounds {
            if block.len() >= cap + 1 { break; }
            am.clear();
            let ed = self.tail_mut().ext_draft.as_mut().unwrap();
            ed.verify_greedy(&block, |a| { am.extend_from_slice(a); 0 })?;
            let mut next = Vec::with_capacity(cap + 1);
            next.push(block[0]);
            for (i, &a) in am.iter().enumerate() {
                if next.len() >= cap + 1 { break; }
                // Rows 0..block.len()-1 see the block's own positions; only the last row proposes a new one.
                if i + 1 < block.len() && keep_seed { next.push(block[i + 1]); } else { next.push(a); }
            }
            let changed = next != block;
            if dbg { crate::say!("ext_block: round {r} len {} -> {} changed={changed}", block.len(), next.len()); }
            block = next;
            if !changed { break; }
            // Rewind the proposal pass so the next round re-reads the anchor.
            self.tail_mut().ext_draft.as_mut().unwrap().restore_state()?;
        }
        self.tail_mut().ext_draft.as_mut().unwrap().restore_state()?;
        if dbg { crate::say!("ext_block: final len {} (seed {})", block.len(), am.len()); }
        *toks = block;
        Ok(())
    }

    pub fn ext_draft_spec_step(&mut self, t: u32, smp: &mut Sampler) -> anyhow::Result<(Vec<u32>, u32, usize)> {
        let cap_delta = if self.has_delta() { self.snap_cap() } else { self.tmax() - 1 };
        let k_max = self.ctx.saturating_sub(self.pos + 1).min(self.k).min(cap_delta).min(self.tmax() - 1);
        let k_eff = if spec_adapt_on() { self.ext_gate.take(k_max) } else { k_max };
        self.ensure_snap();
        let k_eff = if self.has_delta() { k_eff.min(self.nsnap) } else { k_eff };
        if k_eff == 0 || self.rope_offset != 0 || self.tail().ext_draft.is_none() {
            let pre = self.pos;
            let next = if smp.temp <= 0.0 { self.step_greedy(t)? } else { smp.pick(&self.step(t)?)? as u32 };
            if self.ext_draft_reanchor(pre, self.pos).unwrap_or(false) {
                let pos = self.pos;
                let tail = self.tail_mut();
                if let Some(ed) = tail.ext_draft.as_mut() {
                    ed.saved_ids.push(t);
                    ed.pos = pos;
                    ed.save_state()?;
                }
                tail.ext_draft_pend.clear();
            }
            return Ok((vec![t], next, 0));
        }
        let greedy = smp.temp <= 0.0;
        // Specter-lite prefetch (`STRATA_PREFETCH`, default on; `=0` kills it): size the draft-phase routing accumulator; the draft's
        // `after_experts` fills it during the chain below and it is harvested into the target cache's heat
        // right before the verify.
        if std::env::var_os("STRATA_PREFETCH").is_none_or(|v| v != "0") {
            PF_COUNTS.with(|c| {
                let mut c = c.borrow_mut();
                if c.is_empty() { c.resize(self.m.cfg.n_layer * self.m.cfg.n_expert, 0); }
            });
        }
        let mut toks = Vec::with_capacity(k_eff + 1);
        toks.push(t);
        let mut q_dists = Vec::new();
        {
            let tail = self.tail_mut();
            let mut pend = std::mem::take(&mut tail.ext_draft_pend);
            pend.push(t);
            let ed = tail.ext_draft.as_mut().unwrap();
            if greedy {
                let first_d = if pend.len() == 1 {
                    ed.step_greedy(pend[0])?
                } else if pend.len() <= ed.tmax() {
                    ed.verify_greedy(&pend, |_| pend.len() - 1)?.1
                } else {
                    for &pt in &pend[..pend.len() - 1] {
                        let _ = ed.step_greedy(pt)?;
                    }
                    ed.step_greedy(*pend.last().unwrap())?
                };
                toks.push(first_d);
            } else {
                let logits = if pend.len() == 1 {
                    ed.step(pend[0])?
                } else if pend.len() <= ed.tmax() {
                    ed.verify(&pend)?.pop().unwrap()
                } else {
                    let mut last_l = Vec::new();
                    for &pt in &pend {
                        last_l = ed.step(pt)?;
                    }
                    last_l
                };
                let (d0, q0) = smp.draft_dist(&logits)?;
                toks.push(d0);
                q_dists.push(q0);
            }
            ed.saved_ids.extend_from_slice(&pend);
            ed.save_state()?;
            for i in 1..k_eff {
                let prev_d = toks[i];
                if greedy {
                    toks.push(ed.step_greedy(prev_d)?);
                } else {
                    let l = ed.step(prev_d)?;
                    let (di, qi) = smp.draft_dist(&l)?;
                    toks.push(di);
                    q_dists.push(qi);
                }
            }
        }
        // Specter-lite harvest: inject the draft phase's routing counts into the target cache's heat (by
        // occurrence, capped), so placement swaps in this burst's predicted experts ahead of the verify.
        if std::env::var_os("STRATA_PREFETCH").is_none_or(|v| v != "0") {
            let counts = PF_COUNTS.with(|c| std::mem::take(&mut *c.borrow_mut()));
            if !counts.is_empty() {
                if let Some(cache) = self.cache.as_mut() {
                    let n = self.m.cfg.n_expert;
                    for il in 0..self.m.cfg.n_layer {
                        let mut ids: Vec<i32> = Vec::new();
                        for e in 0..n {
                            let ct = counts.get(il * n + e).copied().unwrap_or(0).min(64);
                            for _ in 0..ct {
                                ids.push(e as i32);
                            }
                        }
                        if !ids.is_empty() {
                            PF_INJECTED_PICKS.fetch_add(ids.len() as u64, std::sync::atomic::Ordering::Relaxed);
                            cache.record(il, &ids);
                        }
                    }
                    PF_HARVESTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    // NOTE: directed synchronous placement here (`prefetch_experts`, top-16/layer) measured
                    // 2.3x SLOWER (640 serial 6 MB copies before the verify) — specter's win needs async copies
                    // beside the draft compute on a side stream, which this is not. Heat injection only: the
                    // fresher counts steer the regular adapt swaps and the cold-range read-ahead.
                }
            }
        }
        let start = self.pos;
        if self.ple_ring.is_some() && self.m.ple_prefetch_enabled() { let _ = self.m.prefetch_ple_sequence(self.ple_prev, &toks); }
        let (n, next) = if greedy {
            self.verify_greedy(&toks, |am| (0..k_eff).take_while(|&i| am[i] == toks[i + 1]).count())?
        } else {
            let l = self.verify(&toks)?;
            let mut n = 0;
            loop {
                if n == k_eff { break (n, smp.pick(&l[n])? as u32); }
                match smp.accept_dist(&l[n], toks[n + 1] as usize, &q_dists[n])? {
                    None => n += 1,
                    Some(x) => break (n, x as u32),
                }
            }
        };
        self.drafts.0 += k_eff;
        self.drafts.1 += n;
        if spec_adapt_on() { self.ext_gate.feedback(k_eff, n, k_max); }
        if n < k_eff {
            self.rollback(start, n + 1)?;
        }
        let anchored = self.ext_draft_reanchor(start, self.pos).unwrap_or(false);
        {
            let pos = self.pos;
            let tail = self.tail_mut();
            let ed = tail.ext_draft.as_mut().unwrap();
            if anchored {
                // Bidirectional sync: the verifier's exact KV now covers [start..pos); catch the draft up to it
                // instead of re-forwarding accepted tokens over its own drifted states.
                ed.saved_ids.extend_from_slice(&toks[1..=n]);
                ed.pos = pos;
                ed.save_state()?;
                tail.ext_draft_pend.clear();
            } else if k_eff > 1 {
                if n == k_eff {
                    ed.saved_ids.extend_from_slice(&toks[1..k_eff]);
                    ed.save_state()?;
                    tail.ext_draft_pend = vec![toks[k_eff]];
                } else {
                    ed.restore_state()?;
                    tail.ext_draft_pend = toks[1..=n].to_vec();
                }
            } else {
                tail.ext_draft_pend = toks[1..=n].to_vec();
            }
        }
        toks.truncate(n + 1);
        Ok((toks, next, n))
    }

    /// Speculative decode with MTP or DFlash. `t` is the next token (picked from the last logits), predicted by hidden row `row`.
    /// Drafts `k` tokens after `t`, verifies [t, drafts..] in one forward and keeps the drafts up to the first one the
    /// main model rejects (`rollback`). Greedy picks the target's argmax of the verify forward, which can differ from plain
    /// `step` decoding at a near tie (other kernels, adaptive draft length); sampling keeps the exact target distribution.
    pub fn spec_step(&mut self, t: u32, row: usize, smp: &mut Sampler) -> anyhow::Result<(Vec<u32>, u32, usize)> {
        if self.tail().dflash.is_some() {
            return self.dflash_spec_step(t, smp);
        }
        if self.tail().ext_draft.is_some() {
            return self.ext_draft_spec_step(t, smp);
        }
        let k = self.k;
        // No draft head (an image prompt dropped it, see `prefill_image`): plain steps.
        if self.pos + k + 1 > self.ctx || self.tail().mtp.is_none() {
            let next = if smp.temp <= 0.0 { self.step_greedy(t)? } else { self.step_sampled(t, smp)? };
            return Ok((vec![t], next, 0));
        }
        let partially_resident = self.parts().any(|p| p.cache.as_ref().is_some_and(|c| !c.fully_resident()));
        let adaptive = std::env::var_os("STRATA_MTP_ADAPT").is_none_or(|v| v != "0");
        let h = self.tail_mut().mtp.as_mut().unwrap();
        let mut first = std::mem::take(&mut h.pend);
        if first.len() != row { first.clear(); }
        first.push(t);
        let nf = first.len();
        let hp = h.pos + nf - 1;
        let hits12 = (h.adapt_window & 0x0FFF).count_ones();
        let hits6 = (h.adapt_window & 0x3F).count_ones();
        // `k` 0 (`decode` near its token limit): the head takes the tokens, nothing is drafted.
        if k == 0 || adaptive && h.adapt_skip > 0 {
            if k > 0 { h.adapt_skip -= 1; }
            let hid = self.row_ptr(row + 1 - nf);
            self.mtp_run(&first, hid, false)?;
            self.tail_mut().mtp.as_mut().unwrap().pos = hp + 1;
            let next = if smp.temp <= 0.0 {
                self.step_greedy(t)?
            } else {
                self.step_sampled(t, smp)?
            };
            return Ok((vec![t], next, 0));
        }
        let is_eagle = h.eagle.is_some();
        let k_eff = if adaptive {
            adaptive_draft_len(k, hits12, hits6, partially_resident, is_eagle)
        } else {
            k
        };
        self.ensure_snap();
        let k_eff = if self.has_delta() { k_eff.min(self.nsnap) } else { k_eff };
        let mut toks = vec![t];
        let mut hid = self.row_ptr(row + 1 - nf);
        for i in 0..k_eff {
            let d = if i == 0 { self.mtp_run(&first, hid, true)? } else { self.mtp_run(&toks[i..=i], hid, true)? };
            hid = self.tail().mtp.as_ref().unwrap().x.addr() + 4 * ((if i == 0 { nf } else { 1 } - 1) * self.row_width()) as u64;
            toks.push(d);
        }
        let start = self.pos;
        if self.ple_ring.is_some() && self.m.ple_prefetch_enabled() { let _ = self.m.prefetch_ple_sequence(self.ple_prev, &toks); }
        let (n, next) = if smp.temp <= 0.0 {
            self.verify_greedy(&toks, |am| (0..k_eff).take_while(|&i| am[i] == toks[i + 1]).count())?
        } else {
            self.verify_spec_sampled(&toks, smp)?
        };
        self.drafts.0 += k_eff;
        self.drafts.1 += n;
        if n < k_eff { self.rollback(start, n + 1)?; }
        // Draft head entries past t were made from draft hidden states: the next call redoes them from main rows.
        let h = self.tail_mut().mtp.as_mut().unwrap();
        h.pos = hp + 1;
        h.pend = toks[1..=n].to_vec();
        h.adapt_window = ((h.adapt_window << 1) | u16::from(n > 0)) & 0x0FFF;
        if adaptive && n == 0
            && adaptive_pause_after_miss(hits12, hits6, partially_resident, is_eagle)
        {
            h.adapt_skip = if is_eagle { 2 } else { 3 };
        }
        toks.truncate(n + 1);
        Ok((toks, next, n))
    }

    /// Hybrid speculative decode combining context suffix/N-gram bursts (`NgramDrafter`) with DFlash / MTP / EAGLE3 drafting:
    /// uses zero-cost high-confidence suffix bursts when matched, falls back to `dflash_spec_step` / `spec_step` on misses,
    /// keeps DFlash KV / `MtpHead` synchronized across N-gram steps, and feeds verified tokens back into `NgramDrafter`.
    pub fn hybrid_spec_step(&mut self, t: u32, row: usize, smp: &mut Sampler) -> anyhow::Result<(Vec<u32>, u32, usize)> {
        let ngram_cap = self.ngram.as_ref().map_or(0, |ng| ngram_draft_cap(&ng.cfg));
        let max_draft = spec_draft_cap(self.k, ngram_cap, self.has_delta(), self.snap_cap(), self.tmax());
        let room_cap = if spec_adapt_on() && self.ngram.is_some() { self.ngram_gate.take(max_draft) } else { max_draft };
        let room = self.ctx.saturating_sub(self.pos + 1).min(room_cap);
        if self.tail().dflash.is_some() {
            let (draft, order) = match self.ngram.as_mut() {
                Some(ng) if room > 0 => ng.draft_with_order(t, room),
                _ => (Vec::new(), 0),
            };
            // Only bypass DFlash when suffix/ngram has a full-block match (`len >= 14 && order >= 8`).
            let strong = draft.len() >= 14 && order >= 8;
            if strong {
                self.dflash_commit_ctx()?;
                let mut toks = Vec::with_capacity(1 + draft.len());
                toks.push(t);
                toks.extend_from_slice(&draft);
                if self.has_delta() { self.ensure_snap(); toks.truncate(1 + self.nsnap); }
                let m = toks.len() - 1;
                let start = self.pos;
                if self.ple_ring.is_some() && self.m.ple_prefetch_enabled() { let _ = self.m.prefetch_ple_sequence(self.ple_prev, &toks); }
                let (n, next) = if smp.temp <= 0.0 {
                    self.verify_greedy(&toks, |am| (0..m).take_while(|&i| am[i] == toks[i + 1]).count())?
                } else {
                    self.verify_spec_sampled(&toks, smp)?
                };
                self.drafts.0 += m;
                self.drafts.1 += n;
                if spec_adapt_on() { self.ngram_gate.feedback(m, n, max_draft); }
                if n < m { self.rollback_tokens(start, n + 1, &toks)?; }
                toks.truncate(n + 1);
                if let Some(ng) = self.ngram.as_mut() { ng.accept(&toks); }
                return Ok((toks, next, n));
            }
            let (toks, next, rw) = self.dflash_spec_step(t, smp)?;
            if let Some(ng) = self.ngram.as_mut() { ng.accept(&toks); }
            return Ok((toks, next, rw));
        }
        let draft = match self.ngram.as_mut() {
            Some(ng) if room > 0 => ng.draft(t, room),
            _ => Vec::new(),
        };
        if draft.is_empty() {
            let (toks, next, rw) = self.spec_step(t, row, smp)?;
            if let Some(ng) = self.ngram.as_mut() { ng.accept(&toks); }
            return Ok((toks, next, rw));
        }
        if self.tail().ext_draft.is_some() {
            let m = draft.len();
            let mut toks = Vec::with_capacity(1 + m);
            toks.push(t);
            toks.extend_from_slice(&draft);
            let greedy = smp.temp <= 0.0;
            self.ext_block_extend(&mut toks, greedy)?;
            if self.has_delta() { self.ensure_snap(); toks.truncate(1 + self.nsnap); }
            let m = toks.len() - 1;
            let start = self.pos;
            if self.ple_ring.is_some() && self.m.ple_prefetch_enabled() { let _ = self.m.prefetch_ple_sequence(self.ple_prev, &toks); }
            let (n, next) = if smp.temp <= 0.0 {
                self.verify_greedy(&toks, |am| (0..m).take_while(|&i| am[i] == toks[i + 1]).count())?
            } else {
                self.verify_spec_sampled(&toks, smp)?
            };
            self.drafts.0 += m;
            self.drafts.1 += n;
            if spec_adapt_on() { self.ngram_gate.feedback(m, n, max_draft); }
            if n < m { self.rollback_tokens(start, n + 1, &toks)?; }
            toks.truncate(n + 1);
            let anchored = self.ext_draft_reanchor(start, self.pos).unwrap_or(false);
            if anchored {
                // Bidirectional sync: the draft's rows for the verified window are the verifier's exact ones now.
                let pos = self.pos;
                let tail = self.tail_mut();
                if let Some(ed) = tail.ext_draft.as_mut() {
                    ed.saved_ids.extend_from_slice(&toks);
                    ed.pos = pos;
                    ed.save_state()?;
                }
                tail.ext_draft_pend.clear();
            } else {
                self.tail_mut().ext_draft_pend.extend_from_slice(&toks);
            }
            if let Some(ng) = self.ngram.as_mut() { ng.accept(&toks); }
            return Ok((toks, next, n));
        }
        if self.tail().mtp.is_none() { let (toks, next) = self.ngram_spec_step(t, smp)?; return Ok((toks, next, 0)); }
        // Advance the draft head over [pend.., t] using previous main hidden states before `verify` overwrites them.
        let h = self.tail_mut().mtp.as_mut().unwrap();
        let mut first = std::mem::take(&mut h.pend);
        if first.len() != row { first.clear(); }
        first.push(t);
        let nf = first.len();
        let hp = h.pos + nf - 1;
        let hid = self.row_ptr(row + 1 - nf);
        self.mtp_run(&first, hid, false)?;

        let mut toks = Vec::with_capacity(1 + draft.len());
        toks.push(t);
        toks.extend_from_slice(&draft);
        if self.has_delta() { self.ensure_snap(); toks.truncate(1 + self.nsnap); }
        let m = toks.len() - 1;
        let start = self.pos;
        if self.ple_ring.is_some() && self.m.ple_prefetch_enabled() { let _ = self.m.prefetch_ple_sequence(self.ple_prev, &toks); }
        let (n, next) = if smp.temp <= 0.0 {
            self.verify_greedy(&toks, |am| (0..m).take_while(|&i| am[i] == toks[i + 1]).count())?
        } else {
            self.verify_spec_sampled(&toks, smp)?
        };
        self.drafts.0 += m;
        self.drafts.1 += n;
        if spec_adapt_on() { self.ngram_gate.feedback(m, n, max_draft); }
        if n < m { self.rollback(start, n + 1)?; }
        let h = self.tail_mut().mtp.as_mut().unwrap();
        h.pos = hp + 1;
        h.pend = toks[1..=n].to_vec();
        if n > 0 {
            h.adapt_window = ((h.adapt_window << 1) | 1) & 0x0FFF;
            h.adapt_skip = 0;
        }
        toks.truncate(n + 1);
        if let Some(ng) = self.ngram.as_mut() { ng.accept(&toks); }
        Ok((toks, next, n))
    }

    /// Speculative decode with context N-gram / lookup cache drafting (`NgramDrafter`).
    /// When no N-gram match is found (`draft.is_empty()`), executes a normal 1-token decode step (`step_greedy` or `step`)
    /// with zero GPU overhead. When `m > 0` draft tokens are proposed, verifies `[t, draft..]` in a single pass and
    /// rolls back any rejected suffix via `rollback_tokens`.
    pub fn ngram_spec_step(&mut self, t: u32, smp: &mut Sampler) -> anyhow::Result<(Vec<u32>, u32)> {
        let max_draft = if self.has_delta() && self.snap_cap() == 0 {
            0
        } else {
            let ngram_cap = self.ngram.as_ref().map_or(0, |ng| ngram_draft_cap(&ng.cfg));
            spec_draft_cap(self.k, ngram_cap, self.has_delta(), self.snap_cap(), self.tmax())
        };
        let room_cap = if spec_adapt_on() && self.ngram.is_some() { self.ngram_gate.take(max_draft) } else { max_draft };
        let room = self.ctx.saturating_sub(self.pos + 1).min(room_cap);
        let mut draft = match self.ngram.as_mut() {
            Some(ng) if room > 0 => ng.draft(t, room),
            _ => Vec::new(),
        };
        if !draft.is_empty() && self.has_delta() {
            self.ensure_snap();
            draft.truncate(self.nsnap);
        }
        if draft.is_empty() {
            if let Some(ng) = self.ngram.as_mut() { ng.accept(&[t]); }
            let next = if smp.temp <= 0.0 {
                self.step_greedy(t)?
            } else {
                self.step_sampled(t, smp)?
            };
            return Ok((vec![t], next));
        }
        let m = draft.len();
        let mut toks = Vec::with_capacity(1 + m);
        toks.push(t);
        toks.extend_from_slice(&draft);
        let start = self.pos;
        let (n, next) = if smp.temp <= 0.0 {
            self.verify_greedy(&toks, |am| (0..m).take_while(|&i| am[i] == toks[i + 1]).count())?
        } else {
            self.verify_spec_sampled(&toks, smp)?
        };
        self.drafts.0 += m;
        self.drafts.1 += n;
        if spec_adapt_on() { self.ngram_gate.feedback(m, n, max_draft); }
        if n < m {
            self.rollback_tokens(start, n + 1, &toks)?;
        }
        toks.truncate(n + 1);
        if let Some(ng) = self.ngram.as_mut() {
            ng.accept(&toks);
        }
        Ok((toks, next))
    }

    /// Force-feed `tokens` sequentially while keeping `MtpHead` (`row` / `pend` / `pos`) and `NgramDrafter`
    /// synchronized with the KV cache. Used to inject `</think>\n\n` when `--thinking-budget` expires.
    pub fn force_tokens(&mut self, tokens: &[u32], row: &mut usize) -> anyhow::Result<Vec<f32>> {
        let mut logits = Vec::new();
        let pre = self.pos;
        let reanchor = GpuModel::ext_draft_reanchor_enabled();
        for &t in tokens {
            if self.mtp.is_some() {
                let mut first = std::mem::take(&mut self.mtp.as_mut().unwrap().pend);
                if first.len() != *row { first.clear(); }
                first.push(t);
                let nf = first.len();
                let hp = self.mtp.as_ref().unwrap().pos + nf - 1;
                let hid = self.row_ptr(*row + 1 - nf);
                self.mtp_run(&first, hid, false)?;
                self.mtp.as_mut().unwrap().pos = hp + 1;
                *row = 0;
            }
            if !reanchor && self.tail().ext_draft.is_some() {
                self.tail_mut().ext_draft_pend.push(t);
            }
            logits = self.step(t)?;
        }
        if reanchor && self.ext_draft_reanchor(pre, self.pos).unwrap_or(false) {
            let pos = self.pos;
            let tail = self.tail_mut();
            if let Some(ed) = tail.ext_draft.as_mut() {
                ed.saved_ids.extend_from_slice(tokens);
                ed.pos = pos;
                ed.save_state()?;
            }
            tail.ext_draft_pend.clear();
        }
        if let Some(ng) = self.ngram.as_mut() { ng.accept(tokens); }
        Ok(logits)
    }

    /// Address of hidden row `row` of the last `step` or `verify`.
    fn row_ptr(&self, row: usize) -> u64 {
        let t = self.tail();
        let base = t.mtp.as_ref().and_then(|h| h.eagle.as_ref()).map_or_else(|| t.x.addr(), |e| e.cur_g.addr());
        base + 4 * (row * self.row_width()) as u64
    }

    /// Floats per hidden row: n_embd, or the whole stack with hyper-connections.
    fn row_width(&self) -> usize { self.m.cfg.hc_n.max(1) * self.m.cfg.n_embd }

    /// Draft head on `tokens` with hidden states at `hid` (rows of n_embd), as one batch at the next draft positions;
    /// returns the argmax of the last token's logits (left in `logits` row 0), or 0 when `head` = false skips the head.
    fn mtp_run(&mut self, tokens: &[u32], hid: u64, head: bool) -> anyhow::Result<u32> {
        self.mtp_run_inner(tokens, hid, head, true)
    }

    fn mtp_run_inner(&mut self, tokens: &[u32], hid: u64, head: bool, allow_short: bool) -> anyhow::Result<u32> {
        if self.next.is_some() { return self.tail_mut().mtp_run_inner(tokens, hid, head, allow_short); }
        let nt = tokens.len();
        // The head's KV grows with the slot's (#150).
        let upto = self.mtp.as_ref().map_or(0, |h| h.pos) + nt;
        self.kv_need(self.cur, upto)?;
        let c = &self.m.cfg;
        let Some(h) = self.mtp.as_mut() else { bail!("MTP head not loaded") };
        if h.pos + nt > self.ctx { bail!("context full ({} tokens; raise --ctx)", self.ctx); }
        let fast = h.eagle.is_some() || (self.cache.as_ref().is_some_and(|c| c.fully_resident()) && self.gpu.moe_mailbox_optional());
        let short_on = head && allow_short && h.eagle.is_none() && h.short.is_some() && h.use_short.get();
        let seq = match h.worker.as_mut() { Some(w) if !fast => w.begin(), _ => 0 };
        let g = &self.gpu;
        let emb: Vec<f32> = tokens.iter().flat_map(|&t| self.m.embed(t)).collect();
        g.put(&emb, &h.emb, 0)?;
        let steps: Vec<i32> = (0..nt).flat_map(|t| [(h.pos + t) as i32, seq as i32]).collect();
        g.put(&steps, &h.step_buf, 0)?;
        // `run` keys are token counts (below 8); the top bit keeps these keys apart from them.
        let gq = gq_min(h.pos, nt);
        let key = { let mut s = std::hash::DefaultHasher::new(); (hid, nt, head, gq, self.cur, short_on).hash(&mut s); s.finish() | 1 << 63 };
        if !self.lora_host { g.graph(key, &mut || self.mtp_forward(hid, nt, head, gq, false, short_on))?; } else { self.mtp_forward(hid, nt, head, gq, false, short_on)?; }
        let is_eagle = self.mtp.as_ref().is_some_and(|h| h.eagle.is_some());
        let mut d = if head { g.get::<i32>(&self.amax, 0, 1)?[0] as u32 } else { if !is_eagle { g.sync()?; } 0 };
        if self.finish(nt, gq, Some((hid, head, short_on)))? && head { d = self.gpu.get::<i32>(&self.amax, 0, 1)?[0] as u32; }
        let h = self.mtp.as_mut().unwrap();
        h.pos += nt;
        if let Some(eg) = &h.eagle {
            if head { d = eg.cfg.d2t.get(d as usize).copied().unwrap_or(d as i32) as u32; }
            return Ok(d);
        }
        if short_on { d = h.short.as_ref().unwrap().ids.get(d as usize).copied().unwrap_or(d); }
        // Fast path: every expert of the draft layer is resident, so nothing can miss and there is nothing to record
        // (R2). The routing counters keep the head's share of the hit rate.
        if fast {
            self.hits += c.n_expert_used;  // the last row's: the rows before it stop at their K and V (`mtp_forward`)
        } else if let (Some(cache), Some(w)) = (self.cache.as_mut(), h.worker.as_ref()) {
            // One mailbox read per layer, as in `after_experts` (each is a bulk copy of the routing words).
            let r = w.routing(c.n_layer);
            self.mailbox_reads.set(self.mailbox_reads.get() + 1);
            let (hits, misses) = tally(&r);
            self.hits += hits;
            self.misses += misses;
            debug_assert!(misses == 0 || !cache.fully_resident(), "a missed expert in a fully resident cache");
            cache.record(c.n_layer, &r.iter().map(|x| x.0).collect::<Vec<_>>());
        }
        Ok(d)
    }

    /// After a forward and its wait: while a MoE combine gave up waiting for the CPU worker (which may be reading
    /// experts from a cold drive; one GPU submission must not outlast the driver's job timeout), wait for the worker
    /// and run the rest of the forward from that combine. `mtp`: the draft head's forward (`mtp_run`'s hid, head)
    /// instead of the model's. Returns whether anything ran again.
    fn finish(&self, nt: usize, gq: i32, mtp: Option<(u64, bool, bool)>) -> anyhow::Result<bool> {
        let mut again = false;
        let mut last = None;
        while self.gpu.stalled() {
            let w = match mtp { Some(_) => self.mtp.as_ref().unwrap().worker.as_ref().unwrap(), None => self.worker.as_ref().unwrap() };
            let il = w.stalled_layer().context("a MoE combine gave up waiting, but no layer says so")?;
            // The worker had answered the last time: the GPU does not see the mailbox.
            ensure!(last != Some(il), "moe_combine: the GPU does not see the CPU expert worker's answers. On an AMD RX 9000 \
                (RDNA4) GPU set radv_device_coherent_memory=true in the environment");
            last = Some(il);
            w.wait_done(il)?;
            match mtp {
                Some((hid, head, short_on)) => self.mtp_forward(hid, nt, head, gq, true, short_on)?,
                None => self.forward(nt, gq, Some(il))?,
            }
            self.gpu.sync()?;
            self.resumed.set(self.resumed.get() + 1);
            again = true;
        }
        Ok(again)
    }

    /// Enqueue the draft head (see `mtp_run`).
    fn mtp_forward(&self, hid: u64, nt: usize, head: bool, gq: i32, resume: bool, short_on: bool) -> anyhow::Result<()> {
        let (c, g, h) = (&self.m.cfg, &self.gpu, self.mtp.as_ref().unwrap());
        if let Some(eg) = &h.eagle {
            let ec = &eg.cfg;
            let (eps, ne, hp) = (ec.eps, c.n_embd, self.bufs["h"].addr());
            let (eh, x) = (h.eh.addr(), h.x.addr());
            let (nh, nkv, hd) = (ec.n_head, ec.n_head_kv, ec.head_dim);
            let kv = nkv * hd;
            g.rms_norm(h.emb.addr(), ne, h.enorm.ptr, eh, 2 * ne, ne, nt, eps)?;
            g.rms_norm(hid, ne, h.hnorm.ptr, eh + 4 * ne as u64, 2 * ne, ne, nt, eps)?;
            if ec.norm_before_residual {
                g.rms_norm(hid, ne, h.hnorm.ptr, x, ne, ne, nt, eps)?;
            } else if hid != x {
                g.memset(&h.x)?;
                g.add(x, hid, nt * ne)?;
            }
            let Mixer::Attn { q, k, v, o, kc, vc, .. } = &h.layer.mixer else { unreachable!() };
            let Ffn::Dense { gate, up, down } = &h.layer.ffn else { unreachable!() };
            g.batch(&mut || {
                self.mv(q, eh, 2 * ne, eg.q.addr(), nh * hd, nt)?;
                self.mv(k, eh, 2 * ne, eg.k.addr(), kv, nt)?;
                self.mv(v, eh, 2 * ne, eg.v.addr(), kv, nt)
            })?;
            g.batch(&mut || {
                g.rope_neox(eg.q.addr(), hd, nt * nh, nh, ec.n_rot, h.step_buf.addr(), ec.rope_base)?;
                g.rope_neox(eg.k.addr(), hd, nt * nkv, nkv, ec.n_rot, h.step_buf.addr(), ec.rope_base)
            })?;
            g.kv_store(eg.k.addr(), eg.v.addr(), kc[self.cur].addr(), vc[self.cur].addr(), kv, nt, h.step_buf.addr(), hd)?;
            // The head's cache is VRAM even under `STRATA_KV_HOST` (see its allocation): decode on the GPU.
            g.attn_decode_q(eg.q.addr(), kc[self.cur].addr(), vc[self.cur].addr(), 0, eg.att.addr(),
                eg.attp.addr(), h.step_buf.addr(), nh, nkv, hd, 1.0 / (hd as f32).sqrt(), gq, nt, 0, 0, 0, 0, 0)?;
            self.mv(o, eg.att.addr(), nh * hd, self.bufs["mix"].addr(), ne, nt)?;
            g.rms_norm_q(x, ne, h.layer.post_norm.as_ref().unwrap().ptr, hp, ne, ne, nt, eps, 0, self.bufs["mix"].addr())?;
            g.batch(&mut || {
                self.mv(gate, hp, ne, eg.ge.addr(), ec.n_ff, nt)?;
                self.mv(up, hp, ne, eg.ue.addr(), ec.n_ff, nt)
            })?;
            g.swiglu(eg.ge.addr(), eg.ue.addr(), nt * ec.n_ff)?;
            self.mv(down, eg.ge.addr(), ec.n_ff, self.bufs["ye"].addr(), ne, nt)?;
            g.add(x, self.bufs["ye"].addr(), nt * ne)?;
            if head {
                g.rms_norm(x + 4 * ((nt - 1) * ne) as u64, 0, h.head_norm.as_ref().unwrap().ptr, hp, 0, ne, 1, eps)?;
                g.gemv(&eg.output, hp, self.logits.addr())?;
                g.argmax_rows(self.logits.addr(), ec.draft_vocab, 1, self.amax.addr())?;
            }
            return Ok(());
        }
        let (eps, ne, hp) = (c.eps, c.n_embd, self.bufs["h"].addr());
        let (eh, x) = (h.eh.addr(), h.x.addr());
        // Hyper-connections (llama.cpp qwen4exp `graph_mtp`): every stream of the stack at `hid` is projected on its
        // own from [enorm(embed), hnorm(stream)]; `hnorm` is hc_n gammas. Rows of eh and x are hc times as wide.
        let hc = c.hc_n.max(1);
        let (d, e2) = (hc * ne, hc * 2 * ne);
        if !resume {
            for s in 0..hc {
                let (so, eo) = (4 * (s * ne) as u64, eh + 4 * (s * 2 * ne) as u64);
                g.rms_norm(h.emb.addr(), ne, h.enorm.ptr, eo, e2, ne, nt, eps)?;
                g.rms_norm(hid + so, d, h.hnorm.ptr + so, eo + 4 * ne as u64, e2, ne, nt, eps)?;
                self.mv(h.eh_proj.as_ref().unwrap(), eo, e2, x + so, d, nt)?;
            }
        }
        // Only the last row is read: by the head below, and by `spec_step` as the next draft's hidden state. The rows
        // before it are accepted tokens the head had not seen, and all its cache needs of them is their K and V
        // (one layer, so no later row reads their attention or FFN output). At 229K the dense attention they skip is
        // about half of a three-row call's time.
        let (xl, sl) = (x + 4 * ((nt - 1) * d) as u64, h.step_buf.addr() + 8 * (nt - 1) as u64);
        if nt > 1 && !resume { self.layer(c.n_layer, &h.layer, x, h.step_buf.addr(), None, nt - 1, 0, gq, false, true)?; }
        let res = self.layer(c.n_layer, &h.layer, xl, sl, h.worker.as_ref(), 1, 0, gq, resume, false)?;
        if res != 0 { g.add(xl, res, ne)?; }
        if head {
            let last = x + 4 * ((nt - 1) * d) as u64;
            if short_on {
                let sl = h.short.as_ref().unwrap();
                match &h.hc_head {
                    // hc_read leaves the head input in hp and its quantization in hq, as the full-vocabulary path reads them.
                    Some(hr) => {
                        self.hc_read(hr, last, 1, &self.hc_at(), None)?;
                        g.gemv_rows_n(self.output.as_ref().unwrap(), hp, ne, self.bufs["hq"].addr(), sl.buf.addr(), sl.ids.len(), self.logits.addr(), 1)?;
                    }
                    None => {
                        g.rms_norm(last, 0, h.head_norm.as_ref().unwrap().ptr, hp, 0, ne, 1, eps)?;
                        self.dense_head(hp, 1)?; // the shared head of a dense rotated file reads H(s·h)
                        g.gemv_rows(self.output.as_ref().unwrap(), hp, sl.buf.addr(), sl.ids.len(), self.logits.addr())?;
                    }
                }
                g.argmax_rows(self.logits.addr(), sl.ids.len(), 1, self.amax.addr())?;
            } else {
                match &h.hc_head {
                    Some(hr) => {
                        self.hc_read(hr, last, 1, &self.hc_at(), None)?;
                        g.gemvq(self.output.as_ref().unwrap(), hp, ne, self.bufs["hq"].addr(), self.logits.addr(), c.n_vocab, 1)?;
                    }
                    None => {
                        g.rms_norm(last, 0, h.head_norm.as_ref().unwrap().ptr, hp, 0, ne, 1, eps)?;
                        self.dense_head(hp, 1)?; // the shared head of a dense rotated file reads H(s·h)
                        g.gemv(self.output.as_ref().unwrap(), hp, self.logits.addr())?;
                    }
                }
                g.argmax_rows(self.logits.addr(), c.n_vocab, 1, self.amax.addr())?;
            }
        }
        Ok(())
    }

    /// One decoder block on `nt` tokens at `x` (rows of n_embd); `step` points at [position, worker seq] per token.
    /// One layer on x, after adding `res` (the previous layer's pending FFN output, or 0) to it. Returns this
    /// layer's pending FFN output (a dense FFN's, added by the next norm) or 0. `resume`: only the MoE down GEMV and
    /// combine onward, after a combine that gave up waiting for the CPU worker (see `finish`). `kv_only` (an attention
    /// layer, one sequence): stop once the rows' K and V are in the cache.
    fn layer(&self, il: usize, l: &Layer, x: u64, step: u64, worker: Option<&CpuWorker>, nt: usize, res: u64, gq: i32, resume: bool, kv_only: bool) -> anyhow::Result<u64> {
        let c = &self.m.cfg;
        let (g, eps, ne) = (&self.gpu, c.eps, c.n_embd);
        let p = |n: &str| self.bufs[n].addr();
        let rope = self.rope_buf.addr();
        let tree = self.tree_run.borrow().clone();
        let draft_lora = self.draft_lora_run.borrow().clone();
        // A dense rotated file (`config::Hadamard::dense`): the matrices that read "h" read its rotation "hr" (and "hq"
        // quantizes "hr"); ssm_beta and ssm_alpha read the plain "h". `rot` rotates n wide rows of `src` into "hr".
        // The MTP draft block (il = n_layer) is stored plain (`config::Hadamard::from_gguf`).
        let dense = self.hada.as_ref().zip(c.hadamard.as_ref()).filter(|(_, r)| r.dense && il < c.n_layer);
        let hx = if dense.is_some() { "hr" } else { "h" };
        let rot_h = || -> anyhow::Result<()> {
            let Some((s, r)) = dense else { return Ok(()) };
            g.hadamard(p("h"), 0, s[0].addr(), 0, p("hr"), ne, r.block, nt)?;
            g.quant_xq(p("hr"), ne, ne, nt, p("hq"))
        };
        let rot = |src: &'static str, n: usize, perm: u64| -> anyhow::Result<&'static str> {
            let Some((s, r)) = dense else { return Ok(src) };
            g.hadamard(p(src), 0, s[if n == ne { 0 } else { 2 }].addr(), perm, p("hr"), n, r.block, nt)?;
            Ok("hr")
        };
        // Inputs from "h" are quantized once ("hq", after each norm) instead of once per GEMV block.
        let mv = |w: &GpuTensor, x: &str, xs: usize, y: &str, ys: usize|
            if x == "h" { g.gemvq(w, p(hx), xs, p("hq"), p(y), ys, nt) } else { self.mv(w, p(x), xs, p(y), ys, nt) };
        let mv2 = |a: &GpuTensor, b: &GpuTensor, ya: &str, yb: &str| g.gemvq2(a, b, p(hx), ne, p("hq"), p(ya), p(yb), nt);
        let dlora = |il: usize, module: &str, xa: u64, ya: u64| -> anyhow::Result<()> {
            let Some(dl) = draft_lora.as_ref() else { return Ok(()) };
            for f in dl.factors.iter() {
                if f.layer == il && f.module == module {
                    g.lora_delta(f.a.addr(), f.b.addr(), xa, f.in_dim, ya, f.out_dim, nt,
                                 f.in_dim, f.out_dim, f.rank, f.scale)?;
                }
            }
            Ok(())
        };
        // The SwiGLU for a down GEMV of type `ty` (float weights read g itself). Returns the xq for the GEMV.
        let sw = |ty: GgmlType, ga: &str, ua: &str, n: usize, rows: usize, q: &str| -> anyhow::Result<u64> {
            if ty.float_x() { g.swiglu(p(ga), p(ua), rows * n)?; return Ok(0); }
            g.swiglu_q(p(ga), p(ua), n, rows, p(q))
        };
        let (dk, nk, nv) = (c.ssm_d_state, c.ssm_n_group, c.ssm_dt_rank);
        let (dv, channels) = (c.ssm_dv(), c.ssm_d_inner + 2 * nk * dk);
        let (hd, nh, nkv) = (c.head_dim, c.n_head, c.n_head_kv);
        let kv = nkv * hd;
        let sink_addr = match &l.mixer { Mixer::Attn { sink: Some(s), .. } => s.ptr, _ => 0 };
        // A slot with a sliding K/V window (`kv_reserve`) attends its last `kw` positions, rows past its drop `kd`.
        // The draft head's layer (`il` = n_layer) never runs under a window: `kv_reserve` opens none with an MTP head.
        let (kw, kd) = if il < c.n_layer && self.rows.is_empty() && tree.is_none() { self.kv_window() } else { (0, 0) };
        let win = win_min(c.swa.get(il).copied().unwrap_or(false).then_some(c.n_swa).unwrap_or(0), kw);
        let use_rope = c.rope_layer.get(il).copied().unwrap_or(true);
        let vg = self.verify_gemm(nt) && l.hc.is_none() && l.mhc.is_none() && dense.is_none() && tree.is_none();
        let mixer_gemm = vg && ne % 64 == 0 && !matches!(&l.mixer, Mixer::Attn { qsa: Some(_), .. });
        if !resume {
            let ha = self.hc_at();
            // The previous layer's deferred stream write: fused into this layer's first hc_read, or run here when
            // something else reads the stacks first.
            let pend = self.hc_pend.take();
            let pre = (pend != 0).then_some((pend, true));
            if pre.is_some() && (l.ple.is_some() || l.hc.is_none() || l.mhc.is_some()) {
                g.hc_write(x, pend, p("inj"), ne, c.hc_n, nt, true)?;
            }
            let pre = pre.filter(|_| l.ple.is_none() && l.hc.is_some() && l.mhc.is_none());
            if let Some(pl) = &l.ple { self.ple(pl, x, step, nt, &ha)?; }
            if let Some((mk, mhc_a, _)) = &l.mhc {
                let s = c.mhc_streams;
                let d = s * ne;
                if mk & 1 != 0 {
                    if res != 0 { g.add(x, res, nt * ne)?; }
                    g.hc_write(p("mr"), x, 0, ne, 0x100 | 0x400 | s, nt, false)?;
                }
                let ones = self.mhc_ones.as_ref().unwrap().addr();
                g.rms_norm(p("mr"), d, ones, p("xn"), d, d, nt, 1e-6)?;
                self.mv(&mhc_a.weight, p("xn"), d, mhc_a.buf.addr() + 128, mhc_a.out_dim, nt)?;
                let code_a = 0x100 | s | (mhc_a.out_dim << 16);
                g.hc_mix(p("mr"), mhc_a.buf.addr(), p("h"), ne, code_a, nt)?;
                g.rms_norm_q(p("h"), ne, l.attn_norm.as_ref().unwrap().ptr, p("h"), ne, ne, nt, eps, if mixer_gemm { 0 } else { p("hq") }, 0)?;
            } else {
                match (&l.attn_norm, &l.hc) {
                    (Some(an), _) => g.rms_norm_q(x, ne, an.ptr, p("h"), ne, ne, nt, eps, if mixer_gemm || dense.is_some() { 0 } else { p("hq") }, res)?,
                    (None, Some(hc)) => self.hc_read(&hc[0], x, nt, &ha, pre)?,
                    _ => unreachable!(),
                }
            }
            // Probe capture (`STRATA_TAP_DUMP=<path>`): dump this layer's attention-input rows ("h", the
            // post-hyper-connection vector) for offline drafter probes (DLite's `attn_hyper_connection` tap).
            // Record: [layer u32][pos u32][nt u32][nt*ne f32]. Only the tapped layers; probe-only cost.
            {
                static TAP: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> = std::sync::OnceLock::new();
                let on = TAP.get_or_init(|| std::env::var_os("STRATA_TAP_DUMP").and_then(|p| std::fs::File::create(p).ok()).map(std::sync::Mutex::new));
                if on.is_some() && [0usize, 1, 5, 9, 13, 17, 22, 26, 30, 34, 38, 39].contains(&il) {
                    let rows = g.get::<f32>(&self.bufs["h"], 0, nt * ne)?;
                    let mut rec = Vec::with_capacity(12 + rows.len() * 4);
                    rec.extend_from_slice(&(il as u32).to_le_bytes());
                    rec.extend_from_slice(&(self.pos as u32).to_le_bytes());
                    rec.extend_from_slice(&(nt as u32).to_le_bytes());
                    for v in &rows { rec.extend_from_slice(&v.to_le_bytes()); }
                    use std::io::Write;
                    let _ = on.as_ref().unwrap().lock().unwrap().write_all(&rec);
                }
            }
            rot_h()?;
            match &l.mixer {
                Mixer::Delta { qkv, gate, beta, alpha, dt_bias, a, conv_w, norm, out, conv, s, snap } => {
                    // Every allocated snapshot, not `self.k` of them: the count is baked into the captured graph.
                    let (sc, ss, ns, y_sv, b_sv, g_sv) = snap.as_ref().map_or((0, 0, 0, 0, 0, 0), |(c_b, s_b, y_b, b_b, g_b)| {
                        (c_b.addr(), s_b.addr(), s_b.len() / s[self.cur].len(), y_b.addr(), b_b.addr(), g_b.addr())
                    });
                    let rows = !self.rows.is_empty();
                    let save_snap = nt > 1 && !rows && ns > 0 && tree.is_none();
                    let (y_dst, b_dst, g_dst) = if save_snap { (y_sv, b_sv, g_sv) } else { (p("y"), p("beta"), p("g")) };
                    let nn = if (nt == 1 || rows) && dk == 128 { 2 * nk } else { 0 };
                    let at = |n: &str, r: usize, w: usize| p(n) + (4 * r * w) as u64;
                    if mixer_gemm && !rows {
                        g.gemm_dense(qkv, nt, p("h"), ne, p("qkv"), channels, 0)?;
                        // Exact KLSB/BF16/float gates ignore the int8 prequant buffer (`prequant_gemm_x` no-op).
                        g.prequant_gemm_x(gate, nt, p("h"), ne)?;
                        // conv_seq is two dependent passes on Vulkan (the second overwrites the state the first reads), and
                        // a batch has no barrier between its dispatches: it runs before the batch, conv_silu inside it.
                        if nt > 1 { g.conv_seq(p("qkv"), conv[self.cur].addr(), conv_w.ptr, y_dst, channels, c.ssm_conv, nt, sc, self.nsnap)?; }
                        g.batch(&mut || {
                            if nt == 1 { g.conv_silu(p("qkv"), conv[self.cur].addr(), conv_w.ptr, y_dst, channels, c.ssm_conv, nn, eps)?; }
                            g.gemm_dense(gate, nt, p("h"), ne, p("z"), c.ssm_d_inner, crate::backend::SAME_X)?;
                            g.gemm_dense(beta, nt, p("h"), ne, b_dst, nv, crate::backend::SAME_X)?;
                            g.gemm_dense(alpha, nt, p("h"), ne, g_dst, nv, crate::backend::SAME_X)
                        })?;
                    } else {
                        // A backend whose batch runs in order (HIP) reads gate in the qkv launch rather than beside conv_silu.
                        let gate_paired = dense.is_none() && !g.batch_overlaps() && qkv.ty == gate.ty && qkv.cols == gate.cols;
                        if gate_paired { mv2(qkv, gate, "qkv", "z")?; } else { mv(qkv, "h", ne, "qkv", channels)?; }
                        // One token with 128-wide heads: conv_silu also does the q and k l2 norms.
                        // Overlap conv_silu (reads "qkv", writes "y") with gate/beta/alpha GEMVs (read "hq", write "z"/"beta"/"g").
                        // conv_seq stays out of the batch (see above).
                        if nt > 1 && !rows && tree.is_none() { g.conv_seq(p("qkv"), conv[self.cur].addr(), conv_w.ptr, y_dst, channels, c.ssm_conv, nt, sc, self.nsnap)?; }
                        g.batch(&mut || {
                            if rows {
                                for (r, &(sl, _)) in self.rows.iter().enumerate() {
                                    g.conv_silu(at("qkv", r, channels), conv[sl].addr(), conv_w.ptr, at("y", r, channels), channels, c.ssm_conv, nn, eps)?;
                                }
                            } else if nt == 1 && tree.is_none() {
                                g.conv_silu(p("qkv"), conv[self.cur].addr(), conv_w.ptr, y_dst, channels, c.ssm_conv, nn, eps)?;
                            }
                            if !gate_paired { mv(gate, "h", ne, "z", c.ssm_d_inner)?; }
                            if dense.is_some() {
                                self.mv(beta, p("h"), ne, b_dst, nv, nt)?;
                                return self.mv(alpha, p("h"), ne, g_dst, nv, nt);
                            }
                            g.gemvq2(beta, alpha, p("h"), ne, p("hq"), b_dst, g_dst, nt)
                        })?;
                    }
                    dlora(il, "attn_qkv", p("h"), p("qkv"))?;
                    dlora(il, "attn_gate", p("h"), p("z"))?;
                    dlora(il, "ssm_beta", p("h"), b_dst)?;
                    dlora(il, "ssm_alpha", p("h"), g_dst)?;
                    if let Some(tr) = tree.as_ref() {
                        // Tree conv branching: parent-before-child DFS over the layout rows with per-depth state slots.
                        // A fused CUDA tree kernel walks the DFS in one launch with the exact conv_silu arithmetic;
                        // other backends keep the exact per-row replay with the same global scratch stack per model.
                        let conv_buf = &conv[self.cur];
                        let conv_bytes = conv_buf.len();
                        let cs = tr.conv_stack.as_ref().context("tree conv stack missing")?;
                        ensure!(cs.len() >= (tr.row_depths.iter().copied().max().unwrap_or(0) as usize + 2) * conv_bytes,
                            "tree conv scratch too small");
                        g.dtod(conv_buf, 0, cs, 0, conv_bytes)?;
                        if g.supports_fused_tree_scan() {
                            g.conv_silu_tree(p("qkv"), cs.addr(), conv_w.ptr, y_dst, channels, c.ssm_conv, nn, eps,
                                tr.order_addr, tr.depths_addr, tr.row_depths.len(), conv_bytes / 4)?;
                        } else {
                            let cw = tr.conv_work.as_ref().context("tree conv work missing")?;
                            ensure!(cw.len() >= conv_bytes, "tree conv scratch too small");
                            for &r in &tr.dfs_order {
                                let d = tr.row_depths[r] as usize;
                                g.dtod(cs, d * conv_bytes, cw, 0, conv_bytes)?;
                                g.conv_silu(at("qkv", r, channels), cw.addr(), conv_w.ptr, at("y", r, channels), channels, c.ssm_conv, nn, eps)?;
                                g.dtod(cw, 0, cs, (d + 1) * conv_bytes, conv_bytes)?;
                            }
                        }
                    }
                    if nn == 0 { g.l2_norm(y_dst, dk, 2 * nk, channels, nt * 2 * nk, eps)?; }
                    let scale = 1.0 / (dk as f32).sqrt();
                    if let Some(tr) = tree.as_ref() {
                        // Exact FP32 DeltaNet branch scan: the fused CUDA tree kernel walks all DFS rows in one
                        // launch with deltanet_seq's T=1 arithmetic and per-depth state slots; other backends keep
                        // the exact per-row schedule. The committed state (s[cur]) stays at the prefix and is replayed
                        // along the accepted path on commit.
                        let s_buf = &s[self.cur];
                        let s_bytes = s_buf.len();
                        let ss_stack = tr.s_stack.as_ref().context("tree DeltaNet stack missing")?;
                        ensure!(ss_stack.len() >= (tr.row_depths.iter().copied().max().unwrap_or(0) as usize + 2) * s_bytes,
                            "tree DeltaNet scratch too small");
                        g.dtod(s_buf, 0, ss_stack, 0, s_bytes)?;
                        if g.supports_fused_tree_scan() {
                            g.deltanet_tree(y_dst, ss_stack.addr(), b_dst, g_dst, dt_bias.ptr, a.ptr, p("o"),
                                nk, nv, c.k_interleave, dk, dv, scale, channels, s_bytes / 4,
                                tr.order_addr, tr.depths_addr, tr.row_depths.len())?;
                        } else {
                            let sw = tr.s_work.as_ref().context("tree DeltaNet work missing")?;
                            ensure!(sw.len() >= s_bytes, "tree DeltaNet scratch too small");
                            for &r in &tr.dfs_order {
                                let d = tr.row_depths[r] as usize;
                                g.dtod(ss_stack, d * s_bytes, sw, 0, s_bytes)?;
                                g.deltanet(at("y", r, channels), sw.addr(), at("beta", r, nv), at("g", r, nv), dt_bias.ptr, a.ptr,
                                           at("o", r, c.ssm_d_inner), nk, nv, c.k_interleave, dk, dv, scale, 1, channels, 0, 0)?;
                                g.dtod(sw, 0, ss_stack, (d + 1) * s_bytes, s_bytes)?;
                            }
                        }
                    } else if rows {
                        g.batch(&mut || {
                            for (r, &(sl, _)) in self.rows.iter().enumerate() {
                                g.deltanet(at("y", r, channels), s[sl].addr(), at("beta", r, nv), at("g", r, nv), dt_bias.ptr, a.ptr, at("o", r, c.ssm_d_inner),
                                           nk, nv, c.k_interleave, dk, dv, scale, 1, channels, 0, 0)?;
                            }
                            Ok(())
                        })?;
                    } else {
                        g.deltanet_strided(y_dst, s[self.cur].addr(), b_dst, g_dst, dt_bias.ptr, a.ptr, p("o"), nk, nv, c.k_interleave, dk, dv, scale, nt, channels, ss, ns, g.delta_snap_stride())?;
                    }
                    if vg && c.ssm_d_inner % 64 == 0 {
                        g.norm_gate(p("o"), norm.ptr, p("z"), dv, nt * nv, eps)?;
                        g.gemm_dense(out, nt, p("o"), c.ssm_d_inner, p("mix"), ne, 0)?;
                    } else if dense.is_some() {
                        g.norm_gate(p("o"), norm.ptr, p("z"), dv, nt * nv, eps)?;
                        let perm = self.bufs.get("hperm").map_or(0, |b| b.addr());
                        let ox = rot("o", c.ssm_d_inner, perm)?;
                        mv(out, ox, c.ssm_d_inner, "mix", ne)?;
                    } else {
                        let oq = if l.hc.is_some() { g.norm_gate_sig(p("o"), norm.ptr, p("z"), dv, nt * nv, eps, p("oq"))? }
                                 else { g.norm_gate_q(p("o"), norm.ptr, p("z"), dv, nt * nv, eps, p("oq"))? };
                        if oq != 0 { g.gemvq(out, p("o"), c.ssm_d_inner, oq, p("mix"), ne, nt)?; } else { mv(out, "o", c.ssm_d_inner, "mix", ne)?; }
                    }
                    dlora(il, "ssm_out", p("o"), p("mix"))?;
                }
                Mixer::Attn { q, k, v, gate: Some(gate), o, kc, vc, .. } if c.arch == "minicpm5_moe" => {
                    ensure!(self.rows.is_empty() && self.rope_offset == 0 && !self.mrope && kw == 0,
                        "MiniCPM5 decode supports single-slot rows only (no --parallel slots, M-RoPE or windowed KV)");
                    g.batch(&mut || {
                        mv2(q, k, "qg", "kraw")?;
                        mv(v, "h", ne, "v", kv)?;
                        mv(gate, "h", ne, "q", nh * hd)
                    })?;
                    if use_rope {
                        g.rope_neox(p("qg"), hd, nt * nh, nh, c.n_rot, rope, c.rope_base)?;
                        g.rope_neox(p("kraw"), hd, nt * nkv, nkv, c.n_rot, rope, c.rope_base)?;
                    }
                    g.kv_store(p("kraw"), p("v"), kc[self.cur].addr(), vc[self.cur].addr(), kv, nt, step, hd)?;
                    g.attn_decode_q(p("qg"), kc[self.cur].addr(), vc[self.cur].addr(), 0, p("att"), p("attp"), step,
                        nh, nkv, hd, 1.0 / (hd as f32).sqrt(), gq, nt, 0, 0, 0, 0, 0)?;
                    g.sigmoid_mul(p("att"), p("q"), nt * nh * hd)?;
                    mv(o, "att", nh * hd, "mix", ne)?;
                }
                Mixer::Attn { q, k, v, qn, kn, o, kc, vc, qsa, .. } => {
                    let (qn, kn) = (qn.as_ref().context("missing Q normalization")?, kn.as_ref().context("missing K normalization")?);
                    let qs = if c.q_gate { 2 * hd } else { hd };
                    if mixer_gemm {
                        g.gemm_dense(q, nt, p("h"), ne, p("qg"), nh * qs, 0)?;
                        g.batch(&mut || {
                            g.gemm_dense(k, nt, p("h"), ne, p("kraw"), kv, crate::backend::SAME_X)?;
                            g.gemm_dense(v, nt, p("h"), ne, p("v"), kv, crate::backend::SAME_X)
                        })?;
                    } else {
                        g.batch(&mut || { mv2(q, k, "qg", "kraw")?; mv(v, "h", ne, "v", kv) })?;
                    }
                    dlora(il, "attn_q", p("h"), p("qg"))?;
                    dlora(il, "attn_k", p("h"), p("kraw"))?;
                    dlora(il, "attn_v", p("h"), p("v"))?;
                    if !self.rows.is_empty() {
                        // One token per slot (`step_rows`): each row reads and extends its own slot's KV.
                        let at = |n: &str, r: usize, w: usize| p(n) + (4 * r * w) as u64;
                        g.batch(&mut || {
                            for (r, &(sl, _)) in self.rows.iter().enumerate() {
                                if use_rope && self.rope_offset == 0 {
                                    g.rms_norm_rope_qk(at("qg", r, nh * qs), qs, qn.ptr, at("q", r, nh * hd), nh, nh, at("kraw", r, kv), kn.ptr, at("k", r, kv), nkv, nkv,
                                                       hd, eps, c.n_rot, step + 8 * r as u64, c.rope_base, at("v", r, kv), kc[sl].addr(), vc[sl].addr())?;
                                } else {
                                    g.rms_norm(at("qg", r, nh * qs), qs, qn.ptr, at("q", r, nh * hd), hd, hd, nh, eps)?;
                                    g.rms_norm(at("kraw", r, kv), hd, kn.ptr, at("k", r, kv), hd, hd, nkv, eps)?;
                                }
                            }
                            Ok(())
                        })?;
                        if use_rope && self.rope_offset != 0 {
                            g.batch(&mut || {
                                for r in 0..self.rows.len() {
                                    g.rope_neox(at("q", r, nh * hd), hd, nh, nh, c.n_rot, rope + 8 * r as u64, c.rope_base)?;
                                    g.rope_neox(at("k", r, kv), hd, nkv, nkv, c.n_rot, rope + 8 * r as u64, c.rope_base)?;
                                }
                                Ok(())
                            })?;
                        }
                        if !(use_rope && self.rope_offset == 0) {
                            g.batch(&mut || {
                                for (r, &(sl, _)) in self.rows.iter().enumerate() {
                                    g.kv_store(at("k", r, kv), at("v", r, kv), kc[sl].addr(), vc[sl].addr(), kv, 1, step + 8 * r as u64, hd)?;
                                }
                                Ok(())
                            })?;
                        }
                        // QSA: each row pools its key into and selects blocks from its own slot's pooled keys.
                        let (sel, sst) = match (qsa, &self.qsa) {
                            (Some(a), Some(b)) => {
                                mv2(&a.qp, &a.kp, "iq", "ik")?;
                                for (r, &(sl, _)) in self.rows.iter().enumerate() {
                                    g.qsa_pool(at("ik", r, QSA_D), b.ring[sl].addr() + a.ring, a.pool[sl].addr(), a.kn.ptr, step + 8 * r as u64, 1, c.n_rot, c.rope_base, eps, 0)?;
                                }
                                g.rms_norm(p("iq"), QSA_D, a.qn.ptr, p("iqn"), QSA_D, QSA_D, nt * QSA_H, eps)?;
                                for (r, &(sl, _)) in self.rows.iter().enumerate() {
                                    // rope_neox turns row t by position step[0] + t: one call a row, each at its own slot's.
                                    g.rope_neox(at("iqn", r, QSA_H * QSA_D), QSA_D, QSA_H, QSA_H, c.n_rot, rope + 8 * r as u64, c.rope_base)?;
                                    g.qsa_select(at("iqn", r, QSA_H * QSA_D), a.pool[sl].addr(), b.score.addr() + (4 * r * b.nbs) as u64, b.sel.addr() + (4 * r * b.sst) as u64,
                                                 0, step + 8 * r as u64, 0, 1, b.nbs, b.top, b.sst, 0, 0, false)?;
                                }
                                (b.sel.addr(), b.sst)
                            }
                            _ => (0, 0),
                        };
                        // Grouped exact attention: one launch for every row. Each row keeps its own slot's
                        // cache (the `rows_kvt` table `rows_pass` put), its regime (`gq_min_rows` — the
                        // kernels pick per token by step row, where step holds the same positions the
                        // per-row `gq_min(pos, 1)` read; `step_rows` slots are never windowed, so step
                        // row == position), its `attp` partials row and its `sel` row.
                        let mut grouped = false;
                        if *GROUPED_ATTN {
                            if let Some(b) = &self.rows_kvt {
                                let kvt = b.addr() + (8 * (il - self.first) * 2 * self.row_cap) as u64;
                                grouped = g.attn_grouped(p("q"), 0, 0, if c.q_gate { p("qg") } else { 0 }, p("att"), p("attp"),
                                    step, nh, nkv, hd, 1.0 / (hd as f32).sqrt(), gq_min_rows(&self.rows), nt, 0, sel, sst, sink_addr, win, kvt)?;
                            }
                        }
                        if grouped {
                            prefill::note_attn_grouped(nt as u64, 1);
                        } else {
                            prefill::note_attn_fallback(nt as u64, 0);
                            for (r, &(sl, pos)) in self.rows.iter().enumerate() {
                                g.attn_decode_q(at("q", r, nh * hd), kc[sl].addr(), vc[sl].addr(), if c.q_gate { at("qg", r, nh * qs) } else { 0 }, at("att", r, nh * hd),
                                                p("attp"), step + 8 * r as u64, nh, nkv, hd, 1.0 / (hd as f32).sqrt(), gq_min(pos, 1), 1, 0,
                                                if sel == 0 { 0 } else { sel + (4 * r * sst) as u64 }, sst, sink_addr, win)?;
                            }
                        }
                        mv(o, rot("att", nh * hd, 0)?, nh * hd, "mix", ne)?;
                    } else if let Some(tr) = tree.as_ref() {
                        // Tree rows share the KV cache: each row turns at its own path position (rope pair r),
                        // stores into its unique cache row (step[0]..step[0]+nt-1), then tree-masked attention sees
                        // the prefix plus only its ancestors (SWA window and sinks handled by the backend kernel).
                        let at = |n: &str, r: usize, w: usize| p(n) + (4 * r * w) as u64;
                        if use_rope && self.rope_offset == 0 && !self.mrope {
                            g.batch(&mut || {
                                for r in 0..nt {
                                    g.rms_norm_rope_qk(at("qg", r, nh * qs), qs, qn.ptr, at("q", r, nh * hd), nh, nh,
                                        at("kraw", r, kv), kn.ptr, at("k", r, kv), nkv, nkv,
                                        hd, eps, c.n_rot, rope + 8 * r as u64, c.rope_base, 0, 0, 0)?;
                                }
                                Ok(())
                            })?;
                        } else {
                            g.batch(&mut || {
                                g.rms_norm(p("qg"), qs, qn.ptr, p("q"), hd, hd, nt * nh, eps)?;
                                g.rms_norm(p("kraw"), hd, kn.ptr, p("k"), hd, hd, nt * nkv, eps)?;
                                Ok(())
                            })?;
                            if use_rope {
                                g.batch(&mut || {
                                    for r in 0..nt {
                                        g.rope_neox(at("q", r, nh * hd), hd, nh, nh, c.n_rot, rope + 8 * r as u64, c.rope_base)?;
                                        g.rope_neox(at("k", r, kv), hd, nkv, nkv, c.n_rot, rope + 8 * r as u64, c.rope_base)?;
                                    }
                                    Ok(())
                                })?;
                            }
                        }
                        g.kv_store(p("k"), p("v"), kc[self.cur].addr(), vc[self.cur].addr(), kv, nt, step, hd)?;
                        if kv_only { return Ok(0) }
                        let splits = if att_gqa_min() >= 0 && self.pos + nt >= att_gqa_min() as usize { ATT_SPLITS } else { crate::backend::ATT_SPLITS_1 };
                        let xq = if dense.is_some() { 0 } else { p("attq") };
                        g.attn_tree(p("q"), kc[self.cur].addr(), vc[self.cur].addr(), if c.q_gate { p("qg") } else { 0 },
                            p("att"), p("attp"), step, nh, nkv, hd, 1.0 / (hd as f32).sqrt(), nt, xq,
                            sink_addr, win, tr.prefix_rows, tr.tree_base, tr.prefix_logical_start, tr.base_logical,
                            tr.depths_addr, tr.masks_addr, 1, splits)?;
                        if xq != 0 {
                            g.gemvq(o, p("att"), nh * hd, xq, p("mix"), ne, nt)?;
                        } else {
                            mv(o, rot("att", nh * hd, 0)?, nh * hd, "mix", ne)?;
                        }
                        dlora(il, "attn_output", p("att"), p("mix"))?;
                    } else {
                    // The fused kernel turns by `step`, a row under a window: there RoPE takes the positions in `rope`.
                    if use_rope && self.rope_offset == 0 && !self.mrope && kw == 0 {
                        g.batch(&mut || g.rms_norm_rope_qk(p("qg"), qs, qn.ptr, p("q"), nt * nh, nh, p("kraw"), kn.ptr, p("k"), nt * nkv, nkv,
                                                           hd, eps, c.n_rot, step, c.rope_base, p("v"), kc[self.cur].addr(), vc[self.cur].addr()))?;
                    } else {
                        g.batch(&mut || {
                            g.rms_norm(p("qg"), qs, qn.ptr, p("q"), hd, hd, nt * nh, eps)?;
                            g.rms_norm(p("kraw"), hd, kn.ptr, p("k"), hd, hd, nt * nkv, eps)?;
                            Ok(())
                        })?;
                        if use_rope {
                            g.batch(&mut || {
                                // An image token turns each section of pairs by its own position.
                                if let (true, Some(sec)) = (self.mrope, c.mrope_sections) {
                                    g.rope_mrope(p("q"), hd, nt * nh, nh, c.n_rot, self.mrope_buf.addr(), c.rope_base, sec)?;
                                    return g.rope_mrope(p("k"), hd, nt * nkv, nkv, c.n_rot, self.mrope_buf.addr(), c.rope_base, sec);
                                }
                                let rope = if self.mrope { self.mrope_buf.addr() } else { rope };
                                g.rope_neox(p("q"), hd, nt * nh, nh, c.n_rot, rope, c.rope_base)?;
                                g.rope_neox(p("k"), hd, nt * nkv, nkv, c.n_rot, rope, c.rope_base)?;
                                Ok(())
                            })?;
                        }
                        g.kv_store(p("k"), p("v"), kc[self.cur].addr(), vc[self.cur].addr(), kv, nt, step, hd)?;
                    }
                    if kv_only { return Ok(0) }
                    let (sel, sst) = match (qsa, &self.qsa) {
                        (Some(a), Some(b)) => {
                            mv2(&a.qp, &a.kp, "iq", "ik")?;
                            g.qsa_pool(p("ik"), b.ring[self.cur].addr() + a.ring, a.pool[self.cur].addr(), a.kn.ptr, step, nt, c.n_rot, c.rope_base, eps, kd)?;
                            g.rms_norm(p("iq"), QSA_D, a.qn.ptr, p("iqn"), QSA_D, QSA_D, nt * QSA_H, eps)?;
                            // An image row's query turns by its M-RoPE positions, as in attention.
                            match (self.mrope, c.mrope_sections) {
                                (true, Some(sec)) => g.rope_mrope(p("iqn"), QSA_D, nt * QSA_H, QSA_H, c.n_rot, self.mrope_buf.addr(), c.rope_base, sec)?,
                                _ => g.rope_neox(p("iqn"), QSA_D, nt * QSA_H, QSA_H, c.n_rot, if self.mrope { self.mrope_buf.addr() } else { rope }, c.rope_base)?,
                            }
                            g.qsa_select(p("iqn"), a.pool[self.cur].addr(), b.score.addr(), b.sel.addr(), 0, step, 0, nt, b.nbs, b.top, b.sst, 0, kw, il < c.n_layer && self.qsa_par(nt))?;
                            (b.sel.addr(), b.sst)
                        }
                        _ => (0, 0),
                    };
                    let out_gemm = vg && (nh * hd) % 64 == 0;
                    let host = sel == 0 && sink_addr == 0 && win == 0 && il < c.n_layer && crate::host_attn::on_host(il)
                        && g.attn_host(p("q"), kc[self.cur].addr(), vc[self.cur].addr(), if c.q_gate { p("qg") } else { 0 }, p("att"), step, nh, nkv, hd, 1.0 / (hd as f32).sqrt(), nt)?;
                    let aq = if host { 0 } else { g.attn_decode_q(p("q"), kc[self.cur].addr(), vc[self.cur].addr(), if c.q_gate { p("qg") } else { 0 }, p("att"), p("attp"), step, nh, nkv, hd,
                                             1.0 / (hd as f32).sqrt(), gq, nt, if out_gemm || dense.is_some() { 0 } else { p("attq") }, sel, sst, sink_addr, win)? };
                    if out_gemm {
                        g.gemm_dense(o, nt, p("att"), nh * hd, p("mix"), ne, 0)?;
                    } else if aq != 0 {
                        g.gemvq(o, p("att"), nh * hd, aq, p("mix"), ne, nt)?;
                    } else {
                        mv(o, rot("att", nh * hd, 0)?, nh * hd, "mix", ne)?;
                    }
                    }
                }
            }
            let post_hq = match &l.ffn {
                _ if dense.is_some() => 0,
                Ffn::Dense { down, .. } if vg && ne % 64 == 0 && down.cols % 64 == 0 => 0,
                _ => p("hq"),
            };
            if let Some((_, mhc_a, mhc_f)) = &l.mhc {
                let s = c.mhc_streams;
                let d = s * ne;
                let code_a = 0x100 | s | (mhc_a.out_dim << 16);
                g.hc_write(p("mr"), p("mix"), mhc_a.buf.addr(), ne, code_a, nt, false)?;
                let ones = self.mhc_ones.as_ref().unwrap().addr();
                g.rms_norm(p("mr"), d, ones, p("xn"), d, d, nt, 1e-6)?;
                self.mv(&mhc_f.weight, p("xn"), d, mhc_f.buf.addr() + 128, mhc_f.out_dim, nt)?;
                let code_f = 0x100 | s | (mhc_f.out_dim << 16);
                g.hc_mix(p("mr"), mhc_f.buf.addr(), p("h"), ne, code_f, nt)?;
                g.rms_norm_q(p("h"), ne, l.post_norm.as_ref().unwrap().ptr, p("h"), ne, ne, nt, eps, post_hq, 0)?;
            } else {
                match (&l.post_norm, &l.hc) {
                    (Some(pn), _) => g.rms_norm_q(x, ne, pn.ptr, p("h"), ne, ne, nt, eps, post_hq, p("mix"))?,
                    (None, Some(hc)) => self.hc_read(&hc[1], x, nt, &ha, Some((p("mix"), false)))?,
                    _ => unreachable!(),
                }
            }
            rot_h()?;
        }
        {
            match &l.ffn {
                Ffn::Dense { gate, up, down } => {
                    debug_assert!(!resume);
                    if vg && ne % 64 == 0 && down.cols % 64 == 0 {
                        g.gemm_dense(gate, nt, p("h"), ne, p("ge"), down.cols, 0)?;
                        g.gemm_dense(up, nt, p("h"), ne, p("ge"), down.cols, 1 | crate::backend::SAME_X)?;
                        g.gemm_dense(down, nt, p("ge"), down.cols, p("ye"), ne, 0)?;
                    } else {
                        g.batch(&mut || mv2(gate, up, "ge", "ue"))?;
                        dlora(il, "ffn_gate", p("h"), p("ge"))?;
                        dlora(il, "ffn_up", p("h"), p("ue"))?;
                        if let Some((s, r)) = dense {
                            g.hadamard(p("ge"), p("ue"), s[1].addr(), 0, p("ge"), down.cols, r.block, nt)?;
                            self.mv(down, p("ge"), down.cols, p("ye"), ne, nt)?;
                        } else {
                            let down_lora = draft_lora.as_ref().is_some_and(|dl|
                                dl.factors.iter().any(|f| f.layer == il && f.module == "ffn_down"));
                            let q = if down.has_klsb() {
                                g.swiglu(p("ge"), p("ue"), nt * down.cols)?;
                                0
                            } else if down_lora && !down.ty.float_x() {
                                // Draft LoRA needs the f32 activation; swiglu_q quantizes without overwriting "ge".
                                g.swiglu(p("ge"), p("ue"), nt * down.cols)?;
                                g.quant_xq(p("ge"), down.cols, down.cols, nt, p("ffq"))?;
                                p("ffq")
                            } else {
                                sw(down.ty, "ge", "ue", down.cols, nt, "ffq")?
                            };
                            g.gemvq(down, p("ge"), down.cols, q, p("ye"), ne, nt)?;
                            dlora(il, "ffn_down", p("ge"), p("ye"))?;
                        }
                    }
                    if let Some((mk, _, mhc_f)) = &l.mhc {
                        let leave_bit = if mk & 2 != 0 { 0x200 } else { 0 };
                        let code_f = 0x100 | leave_bit | c.mhc_streams | (mhc_f.out_dim << 16);
                        g.hc_write(p("mr"), p("ye"), mhc_f.buf.addr(), ne, code_f, nt, false)?;
                        if mk & 2 != 0 {
                            g.dtod(&self.bufs["ye"], 0, &self.x, 0, 4 * nt * ne)?;
                        }
                        return Ok(0);
                    }
                    return Ok(p("ye"));
                }
                Ffn::Moe { router, shared, bias } => {
                    let k = c.n_expert_used;
                    let kt = nt * k;
                    let ids = self.ids.addr();
                    let cache = self.cache.as_ref().unwrap();
                    let lx = cache.layer(il).unwrap();
                    let [mg, mu, md] = lx.mats;
                    let [(wg, sg), (wu, su), (wd, sd)] = cache.mat_addrs(lx);
                    let [(rg, ig, _), (ru, iu, _), (rd, id_idx, _)] = cache.side_addrs(lx);
                    let (kl_g, kl_u, kl_d) = (mg.klsb_source(), mu.klsb_source(), md.klsb_source());
                    let (dec_g, dec_u, dec_d) = (mg.decoded_bf16(), mu.decoded_bf16(), md.decoded_bf16());
                    // Canonical BF16 mode (§2.6): native BF16 expert slots run the exact tree
                    // kernels over their BF16 bytes, bit-identical to the KLSB sidecar path.
                    let canon_bf16 = crate::model::canonical_bf16_asked() && g.supports_klsb();
                    let (can_g, can_u, can_d) = (
                        canon_bf16 && mg.ty == GgmlType::BF16 && mg.cols % 32 == 0,
                        canon_bf16 && mu.ty == GgmlType::BF16 && mu.cols % 32 == 0,
                        canon_bf16 && md.ty == GgmlType::BF16 && md.cols % 32 == 0,
                    );
                    // Fail-closed (§2.6): a BF16 expert the tree cannot serve is an error,
                    // never a silent fall-through to tensor-core GEMV under an exactness claim.
                    anyhow::ensure!(!canon_bf16 || !(mg.ty == GgmlType::BF16 && mg.cols % 32 != 0) && !(mu.ty == GgmlType::BF16 && mu.cols % 32 != 0) && !(md.ty == GgmlType::BF16 && md.cols % 32 != 0),
                        "canonical BF16 mode: BF16 expert tensor with cols not a multiple of 32 (fail-closed)");
                    let slots = self.slots.addr();
                    let (mut sq, mut dq) = (0, 0);
                    let w = worker.unwrap();
                    // Fully resident (and the backend takes a null mailbox): no CPU part, so `mb = 0` makes the
                    // kernels skip every mailbox store and the combine never waits (R2). Vulkan reads the mailbox
                    // unconditionally, so `moe_mailbox_optional` keeps its behaviour unchanged.
                    let fast = cache.fully_resident() && g.moe_mailbox_optional();
                    debug_assert!(!fast || (0..c.n_expert).all(|e| cache.slot(il, e) >= 0),
                        "the fast path needs every expert of layer {il} in VRAM");
                    let mb = if fast { 0 } else { w.dev + (4 * il * w.layout.stride) as u64 };
                    if !fast { self.mailbox_writes.set(self.mailbox_writes.get() + 1); }
                    // The previous token's routing of this layer, for the next token's prefetch (R3a).
                    let pid = self.pids.as_ref().map_or(0, |b| b.addr() + (4 * k * il) as u64);
                    // Resuming: what the skipped part left (the swiglu_q of Vulkan, the only backend that resumes).
                    if resume { dq = if md.ty.float_x() { 0 } else { p("ffq") }; }
                    // Gyro files: the routed experts read the rotated h ("hr") and the rotated SwiGLU output, both as
                    // floats (`config::Hadamard`). The CPU worker rotates the plain h of the mailbox itself.
                    let rot = self.hada.as_ref().zip(c.hadamard.as_ref());
                    let hx = if rot.is_some() { p("hr") } else { p("h") };
                    let swd = || match rot {
                        Some((s, r)) => g.hadamard(p("ge"), p("ue"), s[1].addr(), 0, p("ge"), c.n_ff_exp, r.block, kt).map(|_| 0),
                        None => if kl_d || can_d {
                            g.swiglu(p("ge"), p("ue"), kt * c.n_ff_exp).map(|_| 0)
                        } else {
                            sw(md.ty, "ge", "ue", c.n_ff_exp, kt, "ffq")
                        },
                    };
                    let sw_shared = |s: &Shared| -> anyhow::Result<u64> {
                        if s.down.has_klsb() {
                            g.swiglu(p("shg"), p("shu"), nt * c.n_ff_shexp)?;
                            Ok(0)
                        } else {
                            sw(s.down.ty, "shg", "shu", c.n_ff_shexp, nt, "shq")
                        }
                    };
                    // The host share needs the CPU part (a mailbox) and a backend that is not resuming. KLSB layers
                    // take the exact host path only when their sidecar streams were staged (`HostLayer::klsb`); a
                    // layer without staged sidecar leaves every miss on the CPU exact worker (hs = None, hid/hmin 0).
                    let klsb_layer = kl_g || kl_u || kl_d;
                        let hs = self.host_exp.as_ref().filter(|_| !fast && !resume && rot.is_none() && !canon_bf16)
                        .and_then(|h| h.layers.get(il).copied().flatten()
                            .filter(|l| if klsb_layer { l.klsb.is_some() } else { l.klsb.is_none() })
                            .map(|l| (h.hid.addr(), h.hmin, l)));
                    let (hid, hmin) = hs.map_or((0, 0), |(a, n, _)| (a, n));
                    // Prefetch the next layer's predicted experts while this layer runs (knob off by default).
                    if !resume { self.prefetch_next(il, &**g, cache, k)?; }
                    // The shared expert's GEMVs and swiglu share batches with the routed ones.
                    let sh_gemm = vg && ne % 64 == 0 && shared.as_ref().is_some_and(|s| s.gate.cols % 64 == 0 && s.down.cols % 64 == 0);
                    if !resume {
                    if sh_gemm {
                        let s = shared.as_ref().unwrap();
                        g.gemm_dense(&s.gate, nt, p("h"), ne, p("shg"), c.n_ff_shexp, 0)?;
                        g.batch(&mut || {
                            if let Some(gi) = &s.gate_inp { mv2(router, gi, "rl", "sg")?; } else { mv(router, "h", ne, "rl", c.n_expert)?; }
                            g.gemm_dense(&s.up, nt, p("h"), ne, p("shg"), c.n_ff_shexp, 1 | crate::backend::SAME_X)
                        })?;
                    } else {
                        g.batch(&mut || {
                            if let Some(s) = shared {
                                if let Some(gi) = &s.gate_inp { mv2(router, gi, "rl", "sg")?; } else { mv(router, "h", ne, "rl", c.n_expert)?; }
                                // With a CPU part the shared expert waits for the route below.
                                if fast { mv2(&s.gate, &s.up, "shg", "shu")?; }
                            } else { mv(router, "h", ne, "rl", c.n_expert)?; }
                            Ok(())
                        })?;
                    }
                    let route = || match bias {
                        Some(bias) => g.minicpm5_moe_route(p("rl"), bias.ptr, c.n_expert, k, c.expert_weights_scale, lx.table_dev.addr(), ids, p("wts"), slots, p("wh"), p("h"), mb, ne, w.layout.h, step, nt, pid, hid, hmin),
                        None => g.moe_route(p("rl"), c.n_expert, k, c.expert_weights_scale, lx.table_dev.addr(), ids, p("wts"), slots, p("wh"), p("h"), mb, ne, w.layout.h, step, nt, pid, c.router_sigmoid, hid, hmin),
                    };
                    // With a CPU part the route (which raises the worker's request) goes right after the router, so the
                    // shared expert's gate/up and the rotation run while the CPU computes its experts: Qwen3.8-Flash-Next
                    // Gyro decode 33.6 -> 33.9 tok/s (6 alternated runs, all 6 won).
                    if !fast {
                        route()?;
                        if !sh_gemm && let Some(s) = shared { mv2(&s.gate, &s.up, "shg", "shu")?; }
                    }
                    // ponytail: a launch of its own; it fits the router's batch if it shows in the decode profile.
                    if let Some((s, r)) = rot { g.hadamard(p("h"), 0, s[0].addr(), 0, hx, ne, r.block, nt)?; }
                    if fast { route()?; }
                    // A backend whose batch runs in order (HIP) does the routed and the shared SwiGLU in one launch.
                    let sw2 = !sh_gemm && rot.is_none() && !g.batch_overlaps() && !md.ty.float_x() && !kl_d
                        && c.n_ff_exp % 32 == 0 && c.n_ff_shexp % 32 == 0
                        && shared.as_ref().is_some_and(|s| !s.down.ty.float_x() && !s.down.has_klsb());
                    // Exact shared + routed SwiGLU in one launch for float / decoded-BF16 (or mixed exact) layers;
                    // each element applies the same silu(g)*u as the two separate `swiglu` calls, bit for bit.
                    let exact_sw2 = !sh_gemm && rot.is_none() && (kl_d || md.ty.float_x())
                        && shared.as_ref().is_some_and(|s| s.down.has_klsb() || s.down.ty.float_x());
                    g.batch(&mut || {
                        if kl_g || kl_u || can_g || can_u {
                            if (dec_g || can_g) && (dec_u || can_u) && (mg.rows, mg.cols) == (mu.rows, mu.cols)
                                && mg.scale.to_bits() == mu.scale.to_bits()
                            {
                                let pair = (wu.wrapping_sub(wg) as i64, p("ue") as i64 - p("ge") as i64);
                                g.moe_gemv_klsb(GgmlType::BF16, mg.rows, mg.cols, wg, sg, pair.0 as u64, pair.1 as u64,
                                    slots, kt, hx, ne, k, p("ge"), mg.scale)?;
                            } else {
                                if kl_g || can_g {
                                    if dec_g || can_g {
                                        g.moe_gemv_klsb(GgmlType::BF16, mg.rows, mg.cols, wg, sg, 0, 0, slots, kt, hx, ne, k, p("ge"), mg.scale)?;
                                    } else {
                                        g.moe_gemv_klsb_mode(mg.ty, mg.rows, mg.cols, wg, sg, rg, ig, slots, kt, hx, ne, k, p("ge"), mg.scale, mg.klsb_kernel_flags())?;
                                    }
                                } else {
                                    g.moe_gemv(mg.ty, mg.rows, mg.cols, wg, sg, slots, kt, hx, ne, k, p("ge"), None, p("hq"))?;
                                }
                                if kl_u || can_u {
                                    if dec_u || can_u {
                                        g.moe_gemv_klsb(GgmlType::BF16, mu.rows, mu.cols, wu, su, 0, 0, slots, kt, hx, ne, k, p("ue"), mu.scale)?;
                                    } else {
                                        g.moe_gemv_klsb_mode(mu.ty, mu.rows, mu.cols, wu, su, ru, iu, slots, kt, hx, ne, k, p("ue"), mu.scale, mu.klsb_kernel_flags())?;
                                    }
                                } else {
                                    g.moe_gemv(mu.ty, mu.rows, mu.cols, wu, su, slots, kt, hx, ne, k, p("ue"), None, p("hq"))?;
                                }
                            }
                        } else if mg.ty == mu.ty && (mg.rows, mg.cols) == (mu.rows, mu.cols) {
                            let pair = (wu.wrapping_sub(wg) as i64, p("ue") as i64 - p("ge") as i64);
                            g.moe_gemv(mg.ty, mg.rows, mg.cols, wg, sg, slots, kt, hx, ne, k, p("ge"), Some(pair), p("hq"))?;
                        } else {
                            g.moe_gemv(mg.ty, mg.rows, mg.cols, wg, sg, slots, kt, hx, ne, k, p("ge"), None, p("hq"))?;
                            g.moe_gemv(mu.ty, mu.rows, mu.cols, wu, su, slots, kt, hx, ne, k, p("ue"), None, p("hq"))?;
                        }
                        // The host share's gate and up beside the cached experts' (the other stream), in few blocks: its
                        // blocks wait on PCIe, and in the usual launch shape they held the SMs the cached GEMVs needed.
                        if let Some((hid, _, hl)) = hs {
                            if let Some(hm) = hl.klsb {
                                g.moe_gemv_klsb_host_mode(mg.rows, mg.cols, hm[0].w, hm[0].w_stride, hm[0].rec, hm[0].idx, hm[0].elems,
                                   hid, kt, hx, ne, k, p("ge"), mg.scale, hm[0].flags)?;
                                g.moe_gemv_klsb_host_mode(mu.rows, mu.cols, hm[1].w, hm[1].w_stride, hm[1].rec, hm[1].idx, hm[1].elems,
                                   hid, kt, hx, ne, k, p("ue"), mu.scale, hm[1].flags)?;
                            } else {
                                debug_assert!(!klsb_layer, "host-share GEMV on a KLSB sidecar layer {il}");
                                g.moe_gemv_blocks(mg.ty, mg.rows, mg.cols, hl.gate, hl.stride_gu, hid, kt, hx, ne, k, p("ge"), Some((hl.up_off, p("ue") as i64 - p("ge") as i64)), p("hq"), HOST_BLOCKS)?;
                            }
                        }
                        if !sh_gemm && !sw2 && !exact_sw2 {
                            if let Some(s) = shared { sq = sw_shared(s)?; }
                        }
                        Ok(())
                    })?;
                    let mut sw_done = false;
                    if exact_sw2 {
                        if g.swiglu2((p("ge"), p("ue"), kt * c.n_ff_exp), (p("shg"), p("shu"), nt * c.n_ff_shexp))? {
                            (dq, sq) = (0, 0);
                        } else {
                            if let Some(s) = shared { sq = sw_shared(s)?; }
                            dq = swd()?;
                        }
                        sw_done = true;
                    }
                    if sw2 {
                        if g.swiglu_q2((p("ge"), p("ue"), c.n_ff_exp, kt, p("ffq")), (p("shg"), p("shu"), c.n_ff_shexp, nt, p("shq")))? {
                            (dq, sq) = (p("ffq"), p("shq"));
                        } else {
                            if let Some(s) = shared { sq = sw_shared(s)?; }
                            dq = swd()?;
                        }
                    }
                    if sh_gemm {
                        let s = shared.as_ref().unwrap();
                        g.gemm_dense(&s.down, nt, p("shg"), c.n_ff_shexp, p("shy"), ne, 0)?;
                        dq = swd()?;
                    } else {
                        g.batch(&mut || {
                            if !sw2 && !sw_done { dq = swd()?; }
                            if let Some(s) = shared { g.gemvq(&s.down, p("shg"), c.n_ff_shexp, sq, p("shy"), ne, nt)?; }
                            Ok(())
                        })?;
                    }
                    }
                    let (sh, sg) = match shared { Some(s) => (p("shy"), if s.gate_inp.is_some() { p("sg") } else { 0 }), None => (0, 0) };
                    // Hyper-connections: the FFN output collects in "mo" (zero) and goes to the streams from there.
                    let fx = if l.hc.is_some() { p("mo") } else { x };
                    let dense_pf_here = self.dense_pf.is_some() && mb != 0 && nt <= 4;
                    if kl_d || can_d {
                        if !dense_pf_here && hs.is_none() {
                            // Exact KLSB down + weighted combine in one launch (decoded BF16 fused kernel; the sidecar
                            // fallback runs the same two exact launches with bit-identical results).
                            let (rec, idx) = if dec_d || can_d { (0, 0) } else { (rd, id_idx) };
                            let mode = if dec_d || can_d { 0 } else { md.klsb_kernel_flags() };
                            g.moe_down_combine_klsb_mode(if dec_d || can_d { GgmlType::BF16 } else { md.ty }, md.rows, md.cols, wd, sd, rec, idx, slots, k,
                                p("ge"), fx, p("ye"), md.scale, p("wh"), sh, sg, mb, w.layout.y, w.layout.ntok, step, nt, mode)?;
                        } else {
                            if dec_d || can_d {
                                g.moe_gemv_klsb(GgmlType::BF16, md.rows, md.cols, wd, sd, 0, 0, slots, kt, p("ge"), md.cols, 1, p("ye"), md.scale)?;
                            } else {
                                g.moe_gemv_klsb_mode(md.ty, md.rows, md.cols, wd, sd, rd, id_idx, slots, kt, p("ge"), md.cols, 1, p("ye"), md.scale, md.klsb_kernel_flags())?;
                            }
                            if let Some((hid, _, hl)) = hs
                                && let Some(hm) = hl.klsb
                            {
                                g.moe_gemv_klsb_host_mode(md.rows, md.cols, hm[2].w, hm[2].w_stride, hm[2].rec, hm[2].idx,
                                    hm[2].elems, hid, kt, p("ge"), md.cols, 1, p("ye"), md.scale, hm[2].flags)?;
                            }
                            if dense_pf_here { self.dense_prefetch_next(il, &**g, mb, slots, kt, step)?; }
                            g.moe_combine(fx, p("ye"), p("wh"), k, sh, sg, mb, w.layout.y, w.layout.ntok, step, slots, md.rows, nt)?;
                        }
                    } else {
                        if let Some((hid, _, hl)) = hs {
                            if let Some(hm) = hl.klsb {
                                g.moe_gemv_klsb_host_mode(md.rows, md.cols, hm[2].w, hm[2].w_stride, hm[2].rec, hm[2].idx,
                                    hm[2].elems, hid, kt, p("ge"), md.cols, 1, p("ye"), md.scale, hm[2].flags)?;
                            } else {
                                g.moe_gemv_blocks(md.ty, md.rows, md.cols, hl.down, hl.stride_d, hid, kt, p("ge"), md.cols, 1, p("ye"), None, dq, HOST_BLOCKS)?;
                            }
                        }
                        if dense_pf_here {
                            // `moe_down_combine`'s two halves (the trait default, which HIP uses), with the prefetch
                            // between them: the resident experts' down GEMV stays ahead of it and overlaps the CPU worker.
                            g.moe_gemv(md.ty, md.rows, md.cols, wd, sd, slots, kt, p("ge"), md.cols, 1, p("ye"), None, dq)?;
                            if let Some((hid, _, hl)) = hs
                                && let Some(hm) = hl.klsb
                            {
                                g.moe_gemv_klsb_host_mode(md.rows, md.cols, hm[2].w, hm[2].w_stride, hm[2].rec, hm[2].idx,
                                    hm[2].elems, hid, kt, p("ge"), md.cols, 1, p("ye"), md.scale, hm[2].flags)?;
                            }
                            self.dense_prefetch_next(il, &**g, mb, slots, kt, step)?;
                            g.moe_combine(fx, p("ye"), p("wh"), k, sh, sg, mb, w.layout.y, w.layout.ntok, step, slots, md.rows, nt)?;
                        } else {
                            g.moe_down_combine(md.ty, md.rows, md.cols, wd, sd, slots, k, p("ge"), p("ye"), dq,
                                                fx, p("wh"), sh, sg, mb, w.layout.y, w.layout.ntok, step, nt)?;
                        }
                    }
                    // The CPU worker adds the deltas of its experts (slot -1); these are the resident ones.
                    for d in self.lora_down.get(&il).into_iter().flatten().filter(|_| !self.lora_host_deltas) {
                        let tmp = self.lora_tmp.as_ref().unwrap().addr();
                        g.lora_rows(d.a.addr(), d.b.addr(), d.rank, c.n_ff_exp, ne, d.nexp, p("ge"), dq, kt, ids, slots, p("wts"), d.mult, tmp, k, fx)?;
                    }
                    if self.lora_host_deltas {
                        let use_ge = md.ty.float_x() || kl_d;
                        self.apply_lora_gpu_down(il, nt, k, c.n_ff_exp, c.n_embd, l.hc.is_some(), use_ge)?;
                    }
                    // Deferred into the next layer's hc_read, where it runs fused with the norm (`hc_defer`).
                    if l.hc.is_some() {
                        if self.hc_defer.get() { self.hc_pend.set(p("mo")); } else { g.hc_write(x, p("mo"), p("inj"), ne, c.hc_n, nt, true)?; }
                    }
                }
            }
        }
        Ok(0)
    }

    /// Whether this part's experts are all in VRAM and the backend takes `mb = 0`: no worker request, no mailbox
    /// write or read, no `record`, no `adapt` (issue #34 R2). Recomputed on every call (after the load and after every
    /// `adapt`), so the flag can never disagree with the placement tables.
    pub fn expert_fast_path(&self) -> bool {
        self.cache.as_ref().is_some_and(|c| c.fully_resident()) && self.gpu.moe_mailbox_optional()
    }

    /// Serve policy: keep the reply's hot experts and routing counts across prompts (see `keep_decode_set`). `serve` turns it on;
    /// a split model's other parts follow through `next`.
    pub fn set_decode_only(&mut self, on: bool) {
        self.keep_decode_set = on;
        // Fewer, larger swaps than a benchmark run: the reply's hot set is learned in a few steps, while 64 swaps
        // every 8 tokens spend more on uploads and page-cache churn than the extra hits return.
        if std::env::var_os("STRATA_ADAPT_EVERY").is_none() { self.adapt_every = 16; }
        if std::env::var_os("STRATA_ADAPT_SWAPS").is_none() { self.adapt_swaps = 16; }
        if let Some(n) = self.next.as_mut() { n.set_decode_only(on); }
    }

    /// The worker sequence number to publish in `step_buf`: 0 on the fast path, where the GPU asks the worker nothing.
    fn begin_seq(&mut self) -> u32 {
        let fast = self.expert_fast_path();
        match self.worker.as_mut() {
            Some(w) if !fast => {
                // Worker-slack proxy (Pass 66, item 3): before raising this token's request, count how many of the
                // previous token's missed layers the worker had already answered. Answered before the next token
                // began = that fetch was ready before it was needed (`hit_ready`); still pending = this token's
                // combine will wait (`hit_late`). See the field docs for why this is a token-granularity proxy.
                let prev = w.seq();
                if prev > 0 {
                    for (i, &m) in self.last_misses.iter().enumerate() {
                        if m == 0 { continue; }
                        if w.answered(self.first + i, prev) { self.hit_ready += 1; } else { self.hit_late += 1; }
                    }
                }
                w.begin()
            }
            _ => 0,
        }
    }

    /// Bytes of routed-expert weights one decode token reads from this part (0: no expert cache).
    pub fn expert_bytes_per_token(&self) -> usize {
        self.cache.as_ref().map_or(0, |c| c.token_bytes(self.m.cfg.n_expert_used))
    }

    /// Hint the next MoE layer's predicted experts into L2 (their routing of the previous token: `pids`) while this
    /// layer runs. R3a, `STRATA_MOE_PREFETCH=1` only (`pids` is None otherwise), a hint with no correctness role.
    fn prefetch_next(&self, il: usize, g: &dyn Backend, cache: &ExpertCache, k: usize) -> anyhow::Result<()> {
        let Some(pids) = &self.pids else { return Ok(()) };
        let last = self.first + self.layers.len();
        let Some(nil) = (il + 1..last).find(|&j| cache.layer(j).is_some()) else { return Ok(()) };
        let Some((table, base, stride, bytes)) = cache.prefetch_geom(nil) else { return Ok(()) };
        g.moe_prefetch(pids.addr() + (4 * k * nil) as u64, k, table, base, stride, bytes)
    }

    /// Read the next layer's dense weights into cache while the combine of layer `il` may wait for the CPU worker
    /// (`STRATA_DENSE_PREFETCH`; `dense_pf` is None otherwise). A hint with no correctness role.
    fn dense_prefetch_next(&self, il: usize, g: &dyn Backend, mb: u64, slots: u64, kt: usize, step: u64) -> anyhow::Result<()> {
        let Some(d) = &self.dense_pf else { return Ok(()) };
        let nx = il + 1 - self.first;
        let Some(&n) = d.n.get(nx).filter(|&&n| n > 0) else { return Ok(()) };
        g.dense_prefetch(mb, slots, kt, step, d.table.addr() + (16 * DENSE_PF_MAX * nx) as u64, n)
    }

    /// First-decode-step settle hook (wave-1 regression fix): a prefill's deferred settle is consumed at
    /// the first sequential decode step after the prompt -- dispatched to the expert cache's staging
    /// thread here (`settle_at_decode`/`publish_staged` in `expert_cache.rs`), so the placement lands
    /// before token ~2 with no TTFT cost, instead of waiting for the next prefill entry (hit 60.6% ->
    /// 55.1% before this hook). No-op when nothing is pending (one `prompt[]` scan per part), during a
    /// step prefill itself (`prompt_recording`), and at prefill-entry consumption, which is unchanged.
    fn decode_entry_hook(&mut self) {
        if self.prompt_recording.get() { return; }
        let mut p = Some(&mut *self);
        while let Some(q) = p {
            if let Some(cache) = q.cache.as_mut() {
                let pos = q.pos as u64;
                if let Err(e) = cache.settle_at_decode(q.m, &*q.gpu, q.keep_decode_set, pos) {
                    crate::say!("deferred settle at first decode step: {e:#}; the experts stay where they are");
                }
            }
            p = q.next.as_deref_mut();
        }
    }

    /// Advance the position and update expert statistics and placement after a token.
    fn apply_lora_gpu_down(&self, il: usize, nt: usize, k: usize, ff: usize, ne: usize, hc: bool, use_ge: bool) -> anyhow::Result<()> {
        if !self.lora_applied.borrow_mut().insert(il) { return Ok(()); }
        let name = format!("blk.{il}.ffn_down_exps.weight");
        let mut adapters: Vec<(f32, f32, &crate::model::LoraEntry)> = Vec::new();
        for lora in &self.m.loras {
            if let Some(e) = lora.entries.get(&name) {
                adapters.push((lora.scale, lora.alpha, e));
            }
        }
        if adapters.is_empty() { return Ok(()); }
        let kt = nt * k;
        let slots = self.gpu.get::<i32>(&self.slots, 0, kt)?;
        let ids = self.gpu.get::<i32>(&self.ids, 0, kt)?;
        let wts = self.gpu.get::<f32>(&self.bufs["wts"], 0, kt)?;
        // activation: float (ge, post-swiglu) for float weights; dequantized ffq (Q8) for quantized
        let mut acts = vec![0f32; kt * ff];
        if use_ge {
            let ge = self.gpu.get::<f32>(&self.bufs["ge"], 0, kt * ff)?;
            acts.copy_from_slice(&ge);
            // The delta reads the plain SwiGLU output, "ge" holds the rotated one.
            if let Some(r) = &self.m.cfg.hadamard { for a in acts.chunks_exact_mut(ff) { r.unrotate(a); } }
        } else {
            let quant_bytes = kt * ff;
            let quant_words = quant_bytes / 4;
            let scale_words = kt * (ff / 32);
            let packed = self.gpu.get::<f32>(&self.bufs["ffq"], 0, quant_words + scale_words)?;
            // quantized region: first quant_words f32s hold int8 bytes; scales follow
            let mut bytes = vec![0u8; quant_bytes];
            for w in 0..quant_words {
                let v = packed[w].to_bits();
                bytes[w*4] = (v & 0xff) as u8;
                bytes[w*4+1] = ((v >> 8) & 0xff) as u8;
                bytes[w*4+2] = ((v >> 16) & 0xff) as u8;
                bytes[w*4+3] = ((v >> 24) & 0xff) as u8;
            }
            let scales = &packed[quant_words..quant_words + scale_words];
            for slot in 0..kt {
                for blk in 0..(ff / 32) {
                    let scale = scales[slot * (ff / 32) + blk];
                    for i in 0..32 {
                        let byte = bytes[slot * ff + blk * 32 + i] as i8;
                        acts[slot * ff + blk * 32 + i] = byte as f32 * scale;
                    }
                }
            }
        }
        let res_buf = if hc { &self.bufs["mo"] } else { &self.x };
        let mut residual = self.gpu.get::<f32>(res_buf, 0, nt * ne)?;
        for t in 0..nt {
            for j in 0..k {
                let slot = t * k + j;
                if slots[slot] < 0 { continue; }
                let expert_id = ids[slot] as usize;
                let w = wts[slot];
                let act = &acts[slot * ff..(slot + 1) * ff];
                for (scale, alpha, entry) in &adapters {
                    let ei = if entry.n_expert == 1 { 0 } else { expert_id };
                    if ei >= entry.n_expert && entry.n_expert > 1 { continue; }
                    let a = &entry.a[ei];
                    let b = &entry.b[ei];
                    let rank = entry.rank;
                    let in_dim = entry.in_dim;
                    let out_dim = entry.out_dim;
                    let mult = if *alpha > 0.0 { *scale * *alpha / rank as f32 } else { *scale };
                    for o in 0..out_dim {
                        let mut s = 0f32;
                        for r in 0..rank {
                            let mut dot = 0f32;
                            for i in 0..in_dim {
                                dot += a[r * in_dim + i] * act[i];
                            }
                            s += b[o * rank + r] * dot;
                        }
                        residual[t * ne + o] += w * mult * s;
                    }
                }
            }
        }
        self.gpu.put(&residual, res_buf, 0)?;
        Ok(())
    }

    fn after_forward(&mut self, nt: usize) -> anyhow::Result<()> {
        self.pos += nt;
        if let Some(df) = self.dflash.as_mut() {
            df.pend_ctx = nt;
        }
        self.after_experts(nt, self.pos)?;
        if let Some(n) = self.next.as_mut() {
            n.adapt_every = self.adapt_every;
            n.adapt_swaps = self.adapt_swaps;
            n.keep_decode_set = self.keep_decode_set;
            n.after_forward(nt)?;
        }
        Ok(())
    }

    /// Expert statistics after a forward of `nt` tokens, and the placement update every `adapt_every` tokens of
    /// `count`.
    fn after_experts(&mut self, nt: usize, count: usize) -> anyhow::Result<()> {
        self.tokens += nt;
        let fast = self.expert_fast_path();
        let k = self.m.cfg.n_expert_used;
        if let (Some(cache), Some(w)) = (self.cache.as_mut(), self.worker.as_ref()) {
            // O-BET-A2-002: advance the CRF token clock and apply the 128-token half-life decay before recording.
            cache.note_token(nt);
            // O-BET-A2-007: collect this token's decode routing for the online co-occurrence prefetch predictor.
            let want_obs = cache.oracle_enabled();
            let mut obs: Vec<(usize, Vec<i32>)> = Vec::new();
            for il in self.first..self.first + self.layers.len() {
                if cache.layer(il).is_none() { continue; }
                // Fast path: every routed expert of the layer is resident by construction, so each token reads k
                // hits and the mailbox is not touched. Reading it back to learn that would cost what R2 removes.
                // Wave 8 note: a fully-resident external draft takes this branch, so its routing never reaches
                // PF_COUNTS here (ids live only in the per-layer device buffer during the forward; the mailbox
                // is not written, mb=0). The shipping draft runs starved-pool (non-fast, see load_part), where
                // the accumulation below fires; `specter_stats()` proves harvest activity either way.
                if fast { self.hits += k * nt; continue; }
                // Routing words from the worker thread's RAM double buffer when available (item 5:
                // no PCIe-mapped mailbox re-read on the decode thread); synchronous fallback otherwise.
                let r = match w.routing_snap(il, w.seq()) {
                    Some(r) => { self.route_snap_hits += 1; r }
                    None => { self.route_snap_misses += 1; w.routing(il) }
                };
                self.mailbox_reads.set(self.mailbox_reads.get() + 1);
                // Specter-lite prefetch accumulator (`STRATA_PREFETCH`, default on): the external draft's routing counts
                // here are harvested by `ext_draft_spec_step` into the target cache's heat before the verify, so
                // the existing adapt/placement swaps in the experts this burst is about to route to (measured
                // draft->target recall 69% vs 42% temporal baseline). Thread-local: decode is single-threaded.
                if self.graph_tag != 0 {
                    PF_COUNTS.with(|c| {
                        let mut c = c.borrow_mut();
                        if !c.is_empty() {
                            let n = self.m.cfg.n_expert;
                            for x in &r {
                                if x.0 >= 0 { c[il * n + x.0 as usize] += 1; }
                            }
                        }
                    });
                }
                // Routing-recall probe (`STRATA_ROUTE_DUMP=<path>`): record this forward's per-layer expert ids
                // (role: 1 = external draft, 0 = target) for offline prefetch-recall analysis. pos already
                // advanced in `after_forward`, so the forward's first row is `pos - nt`.
                {
                    static RDUMP: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> = std::sync::OnceLock::new();
                    let on = RDUMP.get_or_init(|| std::env::var_os("STRATA_ROUTE_DUMP").and_then(|p| std::fs::File::create(p).ok()).map(std::sync::Mutex::new));
                    if let Some(f) = on {
                        let mut rec = Vec::with_capacity(13 + r.len() * 4);
                        rec.push(u8::from(self.graph_tag != 0));
                        rec.extend_from_slice(&il.to_le_bytes());
                        rec.extend_from_slice(&((self.pos - nt) as u32).to_le_bytes());
                        rec.extend_from_slice(&(nt as u32).to_le_bytes());
                        for x in &r { rec.extend_from_slice(&x.0.to_le_bytes()); }
                        use std::io::Write;
                        let _ = f.lock().unwrap().write_all(&rec);
                    }
                }
                let (hits, misses) = tally(&r);
                self.hits += hits;
                self.misses += misses;
                // Pass 66 (items 3/5): picks the zero-copy bus path served (slot -2) are still cache misses for the
                // hit rate, but the GPU computed them from pinned host memory. Count them for `STRATA_BUS_SHARE`.
                self.bus_picks += r.iter().filter(|x| x.2 == -2).count();
                // Pass 66 (item 3): remember this token's per-layer misses for `begin_seq`'s worker-slack check.
                self.last_misses[il - self.first] = misses;
                debug_assert!(misses == 0 || !cache.fully_resident(), "a missed expert in a fully resident cache");
                // Wave 3: step-prefill routing feeds settle's prompt accumulator
                // (placed by the post-prefill settle in prefill()); decode routing
                // feeds the adapt counts as before.
                if self.prompt_recording.get() {
                    cache.record_prompt(il, &r.iter().map(|x| x.0).collect::<Vec<_>>());
                } else {
                    let ids: Vec<i32> = r.iter().map(|x| x.0).collect();
                    cache.record(il, &ids);
                    if want_obs { obs.push((il, ids)); }
                }
            }
            // O-BET-A2-007: learn co-occurrence from this token and warm the predicted next-token experts
            // (residency-only; precision accounted on the following token). Decode only, never during prefill.
            if want_obs && !self.prompt_recording.get() && !obs.is_empty() {
                let obs_refs: Vec<(usize, &[i32])> = obs.iter().map(|(il, ids)| (*il, ids.as_slice())).collect();
                cache.oracle_step(self.m, &obs_refs);
            }
            self.cpu_time = w.busy();
            // No swap can be beneficial with no miss: `adapt` would only scan all 10240 entries (R2).
            let (before, count) = (count - nt, count);
            let every_before = adapt_interval(self.adapt_every, before);
            let every_after = adapt_interval(self.adapt_every, count);
            if !fast && every_after > 0 && !self.prompt_recording.get()
                && (before / every_before < count / every_after || every_before != every_after)
            {
                // Background-staged adapt (item 1): snapshot + dispatch only; faults/copies/sleeps
                // run on the staging thread. `STRATA_ADAPT_ASYNC=0` restores the synchronous adapt.
                cache.adapt_async(self.m, &*self.gpu, self.adapt_swaps, count as u64)?;
            }
            // Publish any staged adapt/settle once at this token boundary (the existing table-sync
            // point): a flag check when nothing is in flight, the table-sync wait only when a plan
            // is staged and generation-current. Also lands a first-decode-step settle before token ~2.
            cache.publish_staged(&*self.gpu, count as u64)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        adaptive_draft_len, adaptive_pause_after_miss, dflash_gate_max, graded_draft_len, ngram_draft_cap, parse_mtp_adapt_thresh,
        spec_draft_cap, DraftGate, GpuModel, split_ends, split_shares, tally, KV_START,
    };
    use crate::gguf::Gguf;
    use crate::model::Model;

    #[test]
    fn adapt_interval_is_more_responsive_for_short_generations() {
        assert_eq!(super::adapt_interval(8, 0), 4);
        assert_eq!(super::adapt_interval(8, 63), 4);
        assert_eq!(super::adapt_interval(8, 64), 8);
        assert_eq!(super::adapt_interval(16, 0), 16, "serve decode-only stride is preserved");
        assert_eq!(super::adapt_interval(0, 0), 0, "adaptation can still be disabled");
        assert_eq!(super::adapt_interval(2, 0), 2);
    }

    #[test]
    fn spec_draft_cap_uses_enabled_ngram_type_caps_and_verify_limit() {
        use crate::ngram::{NgramConfig, SpecType};
        let cfg = |types: Vec<SpecType>, draft_max: usize, mod_n_max: usize, cache_n_draft: usize| NgramConfig {
            types, draft_max, mod_n_max, cache_n_draft, ..Default::default()
        };
        assert_eq!(ngram_draft_cap(&cfg(vec![SpecType::NgramMod], 4, 12, 64)), 12,
            "ngram-mod uses its independent n_max cap, not draft_max");
        assert_eq!(ngram_draft_cap(&cfg(vec![SpecType::NgramCache], 16, 64, 24)), 24,
            "ngram-cache uses cache_n_draft");
        assert_eq!(ngram_draft_cap(&cfg(vec![SpecType::NgramMod], 8, 6, 64)), 6,
            "a disabled type's cap does not count");
        assert_eq!(ngram_draft_cap(&cfg(vec![SpecType::Suffix, SpecType::NgramSimple], 12, 64, 64)), 12);
        assert_eq!(ngram_draft_cap(&cfg(vec![SpecType::NgramMapK, SpecType::NgramMapK4v], 10, 64, 64)), 10);
        assert_eq!(ngram_draft_cap(&cfg(vec![], 7, 64, 64)), 7);
        // Verify capacity bounds the cap; MTP k and the DeltaNet snapshot cap are respected.
        assert_eq!(spec_draft_cap(6, 64, false, 0, 17), 16);
        assert_eq!(spec_draft_cap(6, 12, false, 0, 17), 12);
        assert_eq!(spec_draft_cap(6, 0, false, 0, 5), 4);
        assert_eq!(spec_draft_cap(2, 64, true, 8, 17), 8);
        assert_eq!(spec_draft_cap(2, 64, true, 0, 17), 0);
    }

    #[test]
    fn dflash_shortens_after_misses_and_recovers_within_cap() {
        let (mut block, mut streak) = (8, 0);
        for (accepted, expected) in [(0, 3), (2, 3), (0, 3), (0, 1), (1, 1), (0, 1), (1, 1), (1, 3)] {
            (block, streak) = super::dflash_probe(block, streak, accepted);
            assert_eq!((block - 1).min(3), expected);
        }
    }

    #[test]
    fn draft_head_excludes_saved_image_keys() {
        let ids = [4, 5, 6];
        assert!(!super::image_reuse_keys(&ids, 2, true).starts_with(&ids[..2]));
        assert!(super::image_reuse_keys(&ids, 2, false).starts_with(&ids[..2]));
    }

    /// A parked state's shape is its buffers, not how many tokens it holds: a KV copy holds one row per token of its
    /// own state, so the same layout parked at two lengths is one shape. A draft head set aside drops KV buffers, and
    /// a different row width or slot buffer length is another shape.
    #[test]
    fn parked_shape_is_the_buffers_not_the_token_count() {
        // `kv` is each copy's length in bytes, as `snapshot_saved` writes it (`one row per token`).
        let parked = |ids: usize, slot: &[usize], kv: &[usize]| super::Parked { ids: vec![0; ids], owner: 0, sys: false,
            parts: vec![super::PartCopy { ple_prev: [0, 0], slot: slot.iter().map(|&n| vec![0u8; n]).collect(),
                kv: kv.iter().map(|&n| vec![0u8; n]).collect() }] };
        let base = parked(10, &[4], &[80]);
        assert!(base.same_shape(&parked(20, &[4], &[160])), "the same row width at twice the tokens is one shape");
        assert!(!base.same_shape(&parked(10, &[4], &[80, 80])), "a KV buffer the head set aside changes the shape");
        assert!(!base.same_shape(&parked(10, &[4], &[160])), "a wider KV row is another shape");
        assert!(!base.same_shape(&parked(10, &[8], &[80])), "a longer slot buffer is another shape");
        assert!(!base.same_shape(&parked(20, &[4], &[85])), "a copy that is not a whole row has no width");
        assert!(!base.same_shape(&parked(0, &[4], &[])), "a state with no tokens is not a shape");
        assert!(!base.same_shape(&parked(0, &[], &[])), "neither is one compared with an empty other");
        // The widths are compared by dividing, so no product of two lengths can wrap into a false equality. Both
        // lengths are real allocations, so a wrap would need an allocation no machine has; the division is what keeps
        // that from being the reason the check holds.
    }

    #[test]
    fn prompt_cache_fingerprint_binds_identity_ctx_and_kv() {
        use super::prompt_cache_fingerprint_from;
        let dims = [8u64, 256, 1000, 8, 2, 64, 0, 0];
        let widths = [16usize, 64, 64];
        let base = prompt_cache_fingerprint_from(7, 4096, "q8", "q8", &dims, &widths, 111, 222);
        assert_eq!(base, prompt_cache_fingerprint_from(7, 4096, "q8", "q8", &dims, &widths, 111, 222));
        assert_ne!(base, prompt_cache_fingerprint_from(8, 4096, "q8", "q8", &dims, &widths, 111, 222));
        assert_ne!(base, prompt_cache_fingerprint_from(7, 8192, "q8", "q8", &dims, &widths, 111, 222));
        assert_ne!(base, prompt_cache_fingerprint_from(7, 4096, "f16", "q8", &dims, &widths, 111, 222));
        assert_ne!(base, prompt_cache_fingerprint_from(7, 4096, "q8", "f16", &dims, &widths, 111, 222));
        assert_ne!(base, prompt_cache_fingerprint_from(7, 4096, "q8", "q8", &dims, &widths, 112, 222));
        assert_ne!(base, prompt_cache_fingerprint_from(7, 4096, "q8", "q8", &dims, &widths, 111, 223));
        assert_ne!(base, prompt_cache_fingerprint_from(7, 4096, "q8", "q8", &[9, 256, 1000, 8, 2, 64, 0, 0], &widths, 111, 222));
        assert_ne!(base, prompt_cache_fingerprint_from(7, 4096, "q8", "q8", &dims, &[16, 128, 128], 111, 222));
    }

    #[test]
    fn prompt_cache_round_trip_binds_prefix_and_identity() {
        use super::{Parked, PartCopy, prompt_cache_fingerprint_from, prompt_cache_read_entries, prompt_cache_write_entries};
        let pk = Parked {
            ids: vec![10, 20, 30, 40], owner: 0, sys: false,
            parts: vec![PartCopy { ple_prev: [-1, -1], slot: vec![vec![1, 2, 3, 4]], kv: vec![vec![5, 6, 7, 8]] }],
        };
        let fp = prompt_cache_fingerprint_from(1, 64, "q8", "q8", &[2], &[4], 9, 0);
        let mut buf = Vec::new();
        buf.extend_from_slice(b"STRATAPC");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&fp.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        prompt_cache_write_entries(&mut buf, &[&pk]).unwrap();
        let mut cur = std::io::Cursor::new(&buf[24..]);
        let read = prompt_cache_read_entries(&mut cur, 1, buf.len(), 1, 64).unwrap();
        assert_eq!(read.len(), 1);
        assert_eq!(read[0].ids, pk.ids);
        assert_eq!(read[0].parts[0].kv, pk.parts[0].kv);
        assert!(![10, 20, 31, 40].starts_with(&read[0].ids), "a different prefix must not match");
        assert_ne!(fp, prompt_cache_fingerprint_from(2, 64, "q8", "q8", &[2], &[4], 9, 0));
        assert_ne!(fp, prompt_cache_fingerprint_from(1, 64, "q8", "q8", &[2], &[4], 10, 0));
        assert!(prompt_cache_read_entries(&mut std::io::Cursor::new(&buf[24..]), 1, buf.len(), 1, 2).is_err(),
            "a shorter --ctx must reject the cached prefix");
    }

    #[test]
    fn cache_shrink_restores_on_setup_and_encoder_errors() {
        for setup_fails in [true, false] {
            let mut restored = false;
            let ready = if setup_fails { Err(anyhow::anyhow!("setup")) } else { Ok(()) };
            let result = super::after_cache_shrink::<()>(ready, || {
                assert!(!setup_fails);
                anyhow::bail!("encoder")
            }, || {
                restored = true;
                anyhow::bail!("restore")
            });
            assert!(restored);
            assert_eq!(result.unwrap_err().to_string(), if setup_fails { "setup" } else { "encoder" });
        }
    }

    /// Regression (Qwen3.8-27B, `--parallel 2`, `--kv q8`): a greedy decode past a slot's growing KV wrote the row at
    /// `pos` before reserving it. `verify_greedy` — the forward `step_greedy` runs — was the one forward of the model
    /// that did not call `kv_need`, so at `pos == cap` the KV store landed past the end of the buffer (the Vulkan
    /// "device is gone" of a lost device, one row past a full cache).
    #[test]
    fn greedy_step_grows_the_kv_cache() {
        let dir = std::env::temp_dir().join(format!("strata_kv_grow_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        if let Ok(bk) = crate::backend::open(None, 0) {
            // Two slots and a context past KV_START: each slot's KV starts small and grows on demand, as under
            // `--parallel` (`load_slots` is what serve uses then).
            let ctx = KV_START + 8;
            let mut gm = GpuModel::load_slots(&m, bk, ctx, 0, 0, 2).unwrap();
            let cap0 = *gm.kv_cap.first().expect("a slot's KV that grows on demand");
            assert!(cap0 <= ctx, "{} rows for a {ctx}-token slot", cap0);
            // Decode up to the last row the slot holds: the cache is exactly full, nothing grew yet.
            let mut t = 1u32;
            while gm.pos < cap0 { t = gm.step_greedy(t).unwrap(); }
            assert_eq!(gm.kv_cap[0], cap0, "growth before pos {cap0}");
            // The step that writes row `cap0`: without the reservation it stored past the buffer instead.
            t = gm.step_greedy(t).unwrap();
            assert_eq!(gm.pos, cap0 + 1);
            assert!(gm.kv_cap[0] > cap0, "step_greedy at pos {cap0} left the KV at {} rows", gm.kv_cap[0]);
            // Rows past the old end are filled in a grown cache, and the decode goes on over them.
            gm.step_greedy(t).unwrap();
            assert_eq!(gm.pos, cap0 + 2);
        } else {
            eprintln!("SKIP: no GPU backend");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// `step_greedy` past `ctx` reports the "context full" error `step` does, rather than forwarding past the end of
    /// a KV that has no room left to grow into.
    #[test]
    fn greedy_step_bails_at_the_context_limit() {
        let dir = std::env::temp_dir().join(format!("strata_kv_ctx_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        if let Ok(bk) = crate::backend::open(None, 0) {
            // One slot: no growth, so the KV holds exactly `ctx` rows.
            let ctx = 32;
            let mut gm = GpuModel::load(&m, bk, ctx, 0, 0, 0).unwrap();
            for _ in 0..ctx { gm.step(1).unwrap(); }
            assert_eq!(gm.pos, ctx);
            let err = gm.step_greedy(1).unwrap_err().to_string();
            assert!(err.starts_with("context full"), "{err}");
        } else {
            eprintln!("SKIP: no GPU backend");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Layer counts given as shares come back as the same counts: a calibrated split loads as it was measured.
    #[test]
    fn split_ends_keep_layer_counts() {
        assert_eq!(split_ends(&[12.0, 28.0], 40), [0, 12, 40]);
        assert_eq!(split_ends(&[7.0, 13.0, 21.0], 41), [0, 7, 20, 41]);
        assert_eq!(split_ends(&[30.0, 70.0], 48), [0, 14, 48]);
    }

    /// A split part pays for its own layers; only the last part pays for the output head. Counting the whole model
    /// on every part made a two-slot split believe it had room for one slot.
    #[test]
    fn a_split_part_counts_its_layers_and_the_last_the_head() {
        let dir = std::env::temp_dir().join(format!("strata_part_weights_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let layers = super::part_weight_bytes(&m, 0..m.cfg.n_layer, false);
        let head = super::part_weight_bytes(&m, 0..0, true);
        let full = super::part_weight_bytes(&m, 0..m.cfg.n_layer, true);
        assert!(layers > 0 && head > 0);
        assert_eq!(full, layers + head);
        assert_eq!(super::part_weight_bytes(&m, 0..0, false), 0);
        // A range split in two adds up to the whole: no layer counted twice, none missed.
        let half = m.cfg.n_layer / 2;
        assert_eq!(super::part_weight_bytes(&m, 0..half, false) + super::part_weight_bytes(&m, half..m.cfg.n_layer, true), full);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn split_shares_take_one_positive_number_per_device() {
        assert_eq!(split_shares("30, 70", 2).unwrap(), [30.0, 70.0]);
        assert_eq!(split_shares("1,2.5,1", 3).unwrap(), [1.0, 2.5, 1.0]);
        for bad in ["30", "30,70,10", "30,0", "30,-1", "30,x", "30,inf", ""] {
            assert!(split_shares(bad, 2).unwrap_err().to_string().starts_with("--split"), "{bad:?}");
        }
    }

    /// A prefill chunk belongs to its own slot after `between` ran another slot's decode. Writing it under the
    /// decoding slot's state wrote past that slot's KV capacity (Qwen3.8-27B, `--parallel 2`, two 3k prompts).
    #[test]
    fn a_prefill_chunk_stays_on_its_slot_after_between() {
        let dir = std::env::temp_dir().join(format!("strata_prefill_slot_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        if let Ok(bk) = crate::backend::open(None, 0) {
            let mut gm = GpuModel::load_slots(&m, bk, 256, 16, 0, 2).unwrap();
            gm.short = 0;  // take the chunked prefill, not `step_all`
            // Without the scratch, or with a prompt of one chunk, `prefill_with` never calls `between` and the test
            // would pass without testing anything.
            let chunk = gm.pf.as_ref().expect("no batched prefill scratch: the prompt would go through `step_all`").chunk;
            // Slot 0 is decoding at position 1, as the other request is while a second prompt prefills.
            gm.step(1).unwrap();
            gm.use_slot(1);
            let tokens: Vec<u32> = (1..=20).map(|i| i % 7 + 1).collect();
            assert!(tokens.len() > chunk, "a {} token prompt is one chunk of {chunk}: `between` never runs", tokens.len());
            gm.prefill_with(&tokens, &mut |s| { s.use_slot(0); Ok(()) }).unwrap();
            assert_eq!((gm.cur, gm.pos), (1, tokens.len()), "the next chunk ran on slot {}", gm.cur);
            gm.use_slot(0);
            assert_eq!(gm.pos, 1, "the decoding slot's position moved");
        } else {
            eprintln!("SKIP: no GPU backend");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// R1: a layer's routing gives the hit rate its numbers; a slot < 0 is an expert left on the CPU.
    #[test]
    fn routing_tally_of_a_partial_cache_counts_every_miss() {
        let r = [(4, 0.5, 3), (11, 0.25, -1), (7, 0.25, 0), (9, 0.0, -1)];
        assert_eq!(tally(&r), (2, 2));
        assert_eq!(tally(&[(1, 1.0, -1); 8]), (0, 8));
    }

    /// R1: a fully resident layer cannot miss, which is what the fast path asserts instead of reading the mailbox.
    #[test]
    fn routing_tally_of_a_resident_layer_has_no_miss() {
        let r: Vec<(i32, f32, i32)> = (0..8).map(|e| (e, 0.125, e)).collect();
        assert_eq!(tally(&r), (8, 0));
    }

    #[test]
    fn adaptive_spec_keeps_depth_until_acceptance_collapses() {
        // Cold start has a full 12-step window (adapt_window initializes to 0x0FFF).
        assert_eq!(adaptive_draft_len(4, 12, 6, false, false), 4);
        // Fully resident: one bad step does not throw away MTP depth.
        assert_eq!(adaptive_draft_len(4, 11, 5, false, false), 4);
        assert_eq!(adaptive_draft_len(4, 6, 2, false, false), 4);
        // Fully resident, sustained collapse: one draft, then pause.
        assert_eq!(adaptive_draft_len(4, 2, 0, false, false), 1);
        assert!(adaptive_pause_after_miss(2, 0, false, false));
        // Partial MoE keeps the stricter threshold; no draft slot stays no draft.
        assert_eq!(adaptive_draft_len(4, 10, 6, true, false), 1);
        assert_eq!(adaptive_draft_len(4, 11, 5, true, false), 4);
        assert_eq!(adaptive_draft_len(4, 7, 4, true, true), 4);
        assert_eq!(adaptive_draft_len(4, 6, 3, true, true), 1);
        assert_eq!(adaptive_draft_len(1, 0, 0, false, false), 1);
        // Partial MoE, MTP: a miss pauses drafting only once acceptance has collapsed, as on a fully resident run.
        assert!(!adaptive_pause_after_miss(8, 3, true, false));
        assert!(adaptive_pause_after_miss(2, 0, true, false));
        // Partial MoE, EAGLE3 keeps its own threshold.
        assert!(adaptive_pause_after_miss(3, 1, true, true));
        assert!(!adaptive_pause_after_miss(4, 1, true, true));
        // Graded partial-MoE MTP thresholds: default (11, 11) matches prior cliff; (7, 5) steps k -> 2 -> 1.
        assert_eq!(parse_mtp_adapt_thresh("7,5"), Some((7, 5)));
        assert_eq!(parse_mtp_adapt_thresh("10, 8"), Some((10, 8)));
        assert_eq!(parse_mtp_adapt_thresh("bad"), None);
        assert_eq!(graded_draft_len(3, 11, 11, 11), 3);
        assert_eq!(graded_draft_len(3, 10, 11, 11), 1);
        assert_eq!(graded_draft_len(3, 7, 7, 5), 3);
        assert_eq!(graded_draft_len(3, 6, 7, 5), 2);
        assert_eq!(graded_draft_len(3, 5, 7, 5), 2);
        assert_eq!(graded_draft_len(3, 4, 7, 5), 1);
    }

    #[test]
    fn dflash_gate_ramps_down_to_a_pause_and_back() {
        // The cap: --mtp drafts, never more than the 7-token DSpark block can carry (block_size - 1).
        assert_eq!(dflash_gate_max(6, 7), 6);
        assert_eq!(dflash_gate_max(4, 7), 4);
        assert_eq!(dflash_gate_max(15, 7), 6);
        let mut g = DraftGate::default();
        assert_eq!(g.take(dflash_gate_max(6, 7)), 6); // cold start drafts the full cap
        g.feedback(6, 6, 6); // taken whole: holds the cap
        assert_eq!(g.take(6), 6);
        g.feedback(6, 0, 6); // nothing taken: one shorter
        assert_eq!(g.take(6), 5);
        g.feedback(5, 3, 6); // partial accept: unchanged
        assert_eq!(g.take(6), 5);
        g.feedback(5, 0, 6);
        assert_eq!(g.take(6), 4);
        g.feedback(4, 0, 6);
        assert_eq!(g.take(6), 3);
        g.feedback(3, 0, 6);
        assert_eq!(g.take(6), 2);
        g.feedback(2, 0, 6);
        assert_eq!(g.take(6), 1);
        g.feedback(1, 0, 6); // a single rejected draft pauses drafting
        for _ in 0..DraftGate::PAUSE {
            assert_eq!(g.take(6), 0);
        }
        assert_eq!(g.take(6), 1); // then it tries one again
        g.feedback(1, 1, 6); // accepted: ramps back
        assert_eq!(g.take(6), 2);
    }

    #[test]
    fn kv_retry_needs_the_entire_replacement() {
        let mib = 1 << 20;
        let need = super::kv_replacement_bytes(768 * mib, 3072, 4096);
        assert_eq!(need, 1024 * mib);
        let short = super::kv_growth_shrink(need, 512 * mib, 512 * mib);
        assert_eq!(short, 1088 * mib);
    }

    #[test]
    fn kv_growth_shrink_covers_vram_margin() {
        let (need, free, margin) = (70usize << 20, 515usize << 20, 1024usize << 20);
        let short = super::kv_growth_shrink(need, free, margin);
        assert_eq!(short, (70 + 1024 - 515 + 64) << 20);
        assert!(free + short >= need + margin, "after the shrink and growth the margin is still free");
        // When free is below the margin, the old `need - free + 64 MiB` left only 64 MiB after the growth.
        let old = need.saturating_sub(free).saturating_add(64 << 20);
        assert!(free + old - need < margin);
        // A shrink never underflows when free already covers margin + need.
        assert_eq!(super::kv_growth_shrink(10 << 20, 2000 << 20, margin), 64 << 20);
    }

    #[test]
    fn prompt_cache_reserves_restore_headroom_above_margin() {
        let mib = 1 << 20;
        let (margin, free, cost) = (512 * mib, 281 * mib, 65 * mib);
        let (target, short) = super::prompt_cache_headroom(margin, free, cost);
        assert_eq!(target, (512 + 65 + 64) * mib);
        assert_eq!(short, (512 + 65 + 64 - 281) * mib);
        assert_eq!(free + short - cost, margin + super::PROMPT_CACHE_VRAM_SLACK);
        assert!(free + short - cost >= margin / 2 + super::PROMPT_CACHE_VRAM_SLACK);
        assert_eq!(super::prompt_cache_headroom(0, 4096 * mib, cost), (cost + super::PROMPT_CACHE_VRAM_SLACK, 0));
    }

    #[test]
    fn post_fit_reserve_covers_part_lazy_kv_and_prompt_slack_above_margin() {
        let mib = 1 << 20;
        assert_eq!(super::attn_part_bytes(16, 256, 2048), 1032 * mib);
        assert_eq!(super::attn_part_bytes(16, 256, 1024), 516 * mib);
        assert_eq!(super::attn_part_bytes(16, 256, 256), 129 * mib);
        assert_eq!(super::attn_part_bytes(16, 256, 0), 0);
        let (margin, free) = (512 * mib, 12288 * mib);
        let reserve = super::post_fit_reserve(60 * mib, 330 * mib, 0, super::PROMPT_CACHE_VRAM_SLACK, 0);
        assert_eq!(reserve, (60 + 330 + 64) * mib);
        let cap = free.saturating_sub(margin + reserve);
        assert!(free - cap >= margin + reserve, "the whole reserve stays free above the margin");
        let reserve1024 = super::post_fit_reserve(30 * mib, 0, 509 * mib, 64 * mib, 0);
        assert_eq!(reserve1024, (30 + 509 + 65) * mib);
        let cap1024 = free.saturating_sub(margin + reserve1024);
        assert!(free - cap1024 >= margin + reserve1024);
        assert_eq!(super::post_fit_reserve(0, 0, 0, 0, 0), 0);
        assert_eq!(super::post_fit_reserve(1, 0, 0, 0, 0), 2 * mib);
        // The pool/fill overhead allowance rides above the margin with the rest of the reserve.
        assert_eq!(super::post_fit_reserve(45 * mib, 0, 0, 64 * mib, super::POOL_FILL_OVERHEAD), (45 + 64 + 512 + 1) * mib);
    }

    /// The fast-path method is off without a cache (CPU experts or a dense model): the compile-time check that the
    /// signature stays usable by `Runner::finish`.
    #[test]
    fn no_cache_has_no_fast_path_bytes() {
        fn _uses(g: &GpuModel) -> (bool, usize) { (g.expert_fast_path(), g.expert_bytes_per_token()) }
    }
    /// Device 0 of HIP, else of CUDA; `None` (skip, with both reasons) when neither opens. A HIP error of any kind
    /// skips: in one process HIP does not open again after a Vulkan test (`backend::open(None, ..)` on an AMD card)
    /// ran between two HIP ones (`hipInit`: no ROCm-capable device).
    fn test_device(name: &str) -> Option<Box<dyn crate::backend::Backend>> {
        let hip = match crate::hip::Gpu::new(0) {
            Ok(g) => return Some(Box::new(g)),
            Err(e) => e,
        };
        match crate::cuda::Gpu::new(0) {
            Ok(g) => Some(Box::new(g)),
            Err(e) if e.chain().any(|c| c.to_string() == "CUDA init") => {
                eprintln!("{name}: no HIP or CUDA device, skipping (hip: {hip:#}; cuda: {e:#})");
                None
            }
            Err(e) => panic!("{name}: CUDA device 0: {e:#}"),
        }
    }

    /// Run `f` on the model at `STRATA_MODEL` (skipped without it or a HIP or CUDA device), one slot of 2048 positions whose
    /// attention K/V starts at `KV_START` and grows (`STRATA_KV_GROW_MOE`, so an MoE grows too). Expert placement and
    /// the prefill's CPU share are fixed, so two runs of one prompt compute the same bits.
    fn with_growing_slot(name: &str, f: impl FnOnce(&mut GpuModel<'_>)) { with_growing_slot_ctx(name, 2048, f) }

    /// `with_growing_slot` with a context of `ctx` positions.
    fn with_growing_slot_ctx(name: &str, ctx: usize, f: impl FnOnce(&mut GpuModel<'_>)) {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(p) = std::env::var_os("STRATA_MODEL") else { return eprintln!("{name}: STRATA_MODEL unset, skipping") };
        let Ok(g) = crate::gguf::Gguf::open(p.as_ref()) else { return eprintln!("{name}: {} is not a readable GGUF, skipping", std::path::Path::new(&p).display()) };
        let Some(gpu) = test_device(name) else { return };
        let m = crate::model::Model::load(&g).unwrap();
        // SAFETY: LOCK serializes the tests that set these; no other library test reads them.
        unsafe {
            std::env::set_var("STRATA_KV_GROW_MOE", "1");
            std::env::set_var("STRATA_FIXED_EXPERTS", "1");
            std::env::set_var("STRATA_CPU_FRAC", "0.5");
        }
        let gm = GpuModel::load(&m, gpu, ctx, 256, 3000 << 20, 0);
        unsafe { std::env::remove_var("STRATA_KV_GROW_MOE"); std::env::remove_var("STRATA_FIXED_EXPERTS") }
        let mut gm = gm.unwrap();
        gm.adapt_every = 0;
        assert_eq!((gm.kv_cap.as_slice(), gm.kv0), (&[super::KV_START][..], super::KV_START), "{name}: the slot's K/V does not grow");
        f(&mut gm);
        unsafe { std::env::remove_var("STRATA_CPU_FRAC") }
    }

    /// The current slot's attention K and V caches, read back.
    fn attn_kv(gm: &GpuModel) -> Vec<Vec<u8>> {
        gm.layers.iter().filter_map(|l| match &l.mixer {
            super::Mixer::Attn { kc, vc, .. } => Some([&kc[gm.cur], &vc[gm.cur]]),
            _ => None,
        })
            .flatten().map(|b| gm.gpu.get::<u8>(b, 0, b.len()).unwrap()).collect()
    }

    /// Used prefix rows (`0..rows`) of the current slot's attention K/V caches, read back.
    fn attn_kv_used(gm: &GpuModel, rows: usize) -> Vec<Vec<u8>> {
        let cap = gm.kv_rows();
        gm.layers.iter().filter_map(|l| match &l.mixer {
            super::Mixer::Attn { kc, vc, .. } => Some([&kc[gm.cur], &vc[gm.cur]]),
            _ => None,
        })
            .flatten().map(|b| {
                let all = gm.gpu.get::<u8>(b, 0, b.len()).unwrap();
                let rb = all.len() / cap.max(1);
                all[..(rows * rb).min(all.len())].to_vec()
            }).collect()
    }

    fn cuda_test_backend() -> Option<Box<dyn crate::backend::Backend>> {
        match crate::cuda::Gpu::new(0) {
            Ok(g) => Some(Box::new(g)),
            Err(e) if e.chain().any(|c| c.to_string() == "CUDA init") => {
                eprintln!("CUDA init: {e:#}; skipping tree GPU test");
                None
            }
            Err(e) => panic!("CUDA device 0: {e:#}"),
        }
    }

    /// Recurrent DeltaNet/conv state buffers of the current slot, read back bytewise.
    fn delta_states(gm: &GpuModel) -> Vec<Vec<u8>> {
        gm.layers.iter().filter_map(|l| match &l.mixer {
            super::Mixer::Delta { conv, s, .. } => Some([&conv[gm.cur], &s[gm.cur]]),
            _ => None,
        })
            .flatten().map(|b| gm.gpu.get::<u8>(b, 0, b.len()).unwrap()).collect()
    }

    /// Tiny qwen3moe fixture (1 layer, 4 experts, 2 used, F32) with Q/K norms for GPU tree verification.
    fn make_qwen3moe_tiny(path: &std::path::Path) {
        const N: usize = 64;
        const N_EXPERT: usize = 4;
        let mut kvs = Vec::new();
        let mut n_kv = 0u64;
        let w_str = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
        let mut kv = |k: &str, ty: u32, p: &[u8]| { w_str(&mut kvs, k); kvs.extend(ty.to_le_bytes()); kvs.extend_from_slice(p); n_kv += 1; };
        let mk_s = |v: &str| { let mut p = Vec::new(); w_str(&mut p, v); p };
        let u = |v: u32| v.to_le_bytes().to_vec();
        kv("general.architecture", 8, &mk_s("qwen3moe"));
        kv("tokenizer.ggml.model", 8, &mk_s("gpt2"));
        for (k, v) in [
            ("qwen3moe.block_count", 1u32), ("qwen3moe.embedding_length", N as u32),
            ("qwen3moe.feed_forward_length", N as u32), ("qwen3moe.attention.head_count", 1),
            ("qwen3moe.attention.head_count_kv", 1), ("qwen3moe.attention.key_length", N as u32),
            ("qwen3moe.expert_count", N_EXPERT as u32), ("qwen3moe.expert_used_count", 2),
            ("qwen3moe.expert_feed_forward_length", N as u32),
        ] { kv(k, 4, &u(v)); }
        kv("qwen3moe.attention.layer_norm_rms_epsilon", 6, &1e-6f32.to_le_bytes());
        let mut hdr = Vec::new();
        let mut body = Vec::new();
        let mut n_tensors = 0u64;
        let mut seed = 5u64;
        let mut add_t = |name: &str, dims: &[u64], scale: f32| {
            w_str(&mut hdr, name);
            hdr.extend((dims.len() as u32).to_le_bytes());
            for &d in dims { hdr.extend(d.to_le_bytes()); }
            hdr.extend(0u32.to_le_bytes());
            hdr.extend((body.len() as u64).to_le_bytes());
            let n: usize = dims.iter().product::<u64>() as usize;
            for i in 0..n {
                let v = if scale == 0.0 { 1.0f32 } else { (((seed * 37 + i as u64 * 19 + 5) % 101) as f32 - 51.0) * scale };
                body.extend_from_slice(&v.to_le_bytes());
            }
            seed += 1;
            n_tensors += 1;
            while body.len() % 32 != 0 { body.push(0); }
        };
        let n = N as u64;
        let ne = N_EXPERT as u64;
        add_t("token_embd.weight", &[n, 8], 0.02);
        add_t("output_norm.weight", &[n], 0.0);
        add_t("output.weight", &[n, 8], 0.02);
        add_t("blk.0.attn_norm.weight", &[n], 0.0);
        add_t("blk.0.ffn_norm.weight", &[n], 0.0);
        add_t("blk.0.attn_q_norm.weight", &[n], 0.0);
        add_t("blk.0.attn_k_norm.weight", &[n], 0.0);
        add_t("blk.0.attn_q.weight", &[n, n], 0.01);
        add_t("blk.0.attn_k.weight", &[n, n], 0.01);
        add_t("blk.0.attn_v.weight", &[n, n], 0.01);
        add_t("blk.0.attn_output.weight", &[n, n], 0.01);
        add_t("blk.0.ffn_gate_inp.weight", &[n, ne], 0.01);
        add_t("blk.0.ffn_gate_exps.weight", &[n, n, ne], 0.01);
        add_t("blk.0.ffn_up_exps.weight", &[n, n, ne], 0.01);
        add_t("blk.0.ffn_down_exps.weight", &[n, n, ne], 0.01);
        let mut gg = Vec::new();
        gg.extend(b"GGUF");
        gg.extend(3u32.to_le_bytes());
        gg.extend(n_tensors.to_le_bytes());
        gg.extend(n_kv.to_le_bytes());
        gg.extend(kvs);
        gg.extend(hdr);
        while gg.len() % 32 != 0 { gg.push(0); }
        gg.extend(body);
        std::fs::write(path, &gg).unwrap();
    }

    /// Tiny qwen35 hybrid fixture: 2 layers (Delta, Attn), 64-wide, one attention head, all F32.
    fn make_qwen35_tiny(path: &std::path::Path) {
        let mut kvs = Vec::new();
        let mut n_kv = 0u64;
        let w_str = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
        let mut kv = |k: &str, ty: u32, p: &[u8]| { w_str(&mut kvs, k); kvs.extend(ty.to_le_bytes()); kvs.extend_from_slice(p); n_kv += 1; };
        let mk_s = |v: &str| { let mut p = Vec::new(); w_str(&mut p, v); p };
        let u32v = |v: u32| v.to_le_bytes().to_vec();
        let f32v = |v: f32| v.to_le_bytes().to_vec();
        let bools = |vs: &[bool]| {
            let mut p = Vec::new();
            p.extend(7u32.to_le_bytes());
            p.extend((vs.len() as u64).to_le_bytes());
            p.extend(vs.iter().map(|&v| u8::from(v)));
            p
        };
        let arch_v = mk_s("qwen35");
        kv("general.architecture", 8, &arch_v);
        for (k, v) in [
            ("qwen35.block_count", 2u32), ("qwen35.embedding_length", 64), ("qwen35.feed_forward_length", 64),
            ("qwen35.attention.head_count", 1), ("qwen35.attention.head_count_kv", 1), ("qwen35.attention.key_length", 64),
            ("qwen35.ssm.inner_size", 128), ("qwen35.ssm.state_size", 64), ("qwen35.ssm.group_count", 1),
            ("qwen35.ssm.time_step_rank", 2), ("qwen35.ssm.conv_kernel", 4),
        ] { kv(k, 4, &u32v(v)); }
        kv("qwen35.attention.layer_norm_rms_epsilon", 6, &f32v(1e-6));
        kv("qwen35.attention.recurrent_layers", 9, &bools(&[true, false]));

        let mut hdr = Vec::new();
        let mut body = Vec::new();
        let mut n_tensors = 0u64;
        let mut seed = 3u64;
        let mut add_t = |name: &str, dims: &[u64], scale: f32| {
            w_str(&mut hdr, name);
            hdr.extend((dims.len() as u32).to_le_bytes());
            for &d in dims { hdr.extend(d.to_le_bytes()); }
            hdr.extend(0u32.to_le_bytes());
            hdr.extend((body.len() as u64).to_le_bytes());
            let n: usize = dims.iter().product::<u64>() as usize;
            for i in 0..n {
                let v = if scale == 0.0 { 1.0f32 } else { (((seed * 37 + i as u64 * 19 + 5) % 101) as f32 - 51.0) * scale };
                body.extend_from_slice(&v.to_le_bytes());
            }
            seed += 1;
            n_tensors += 1;
            while body.len() % 32 != 0 { body.push(0); }
        };
        add_t("token_embd.weight", &[64, 8], 0.02);
        add_t("output_norm.weight", &[64], 0.0);
        add_t("output.weight", &[64, 8], 0.02);
        for il in 0..2usize {
            add_t(&format!("blk.{il}.attn_norm.weight"), &[64], 0.0);
            add_t(&format!("blk.{il}.post_attention_norm.weight"), &[64], 0.0);
            add_t(&format!("blk.{il}.ffn_gate.weight"), &[64, 64], 0.01);
            add_t(&format!("blk.{il}.ffn_up.weight"), &[64, 64], 0.01);
            add_t(&format!("blk.{il}.ffn_down.weight"), &[64, 64], 0.01);
        }
        // Layer 0: DeltaNet.
        add_t("blk.0.attn_qkv.weight", &[64, 256], 0.01);
        add_t("blk.0.attn_gate.weight", &[64, 128], 0.01);
        add_t("blk.0.ssm_beta.weight", &[64, 2], 0.01);
        add_t("blk.0.ssm_alpha.weight", &[64, 2], 0.01);
        add_t("blk.0.ssm_dt.bias", &[2], 0.01);
        add_t("blk.0.ssm_a", &[2], 0.01);
        add_t("blk.0.ssm_conv1d.weight", &[4, 256], 0.01);
        add_t("blk.0.ssm_norm.weight", &[64], 0.0);
        add_t("blk.0.ssm_out.weight", &[128, 64], 0.01);
        // Layer 1: gated full attention (q_gate).
        add_t("blk.1.attn_q_norm.weight", &[64], 0.0);
        add_t("blk.1.attn_k_norm.weight", &[64], 0.0);
        add_t("blk.1.attn_q.weight", &[64, 128], 0.01);
        add_t("blk.1.attn_k.weight", &[64, 64], 0.01);
        add_t("blk.1.attn_v.weight", &[64, 64], 0.01);
        add_t("blk.1.attn_output.weight", &[64, 64], 0.01);

        let mut gg = Vec::new();
        gg.extend(b"GGUF");
        gg.extend(3u32.to_le_bytes());
        gg.extend(n_tensors.to_le_bytes());
        gg.extend(n_kv.to_le_bytes());
        gg.extend(kvs);
        gg.extend(hdr);
        while gg.len() % 32 != 0 { gg.push(0); }
        gg.extend(body);
        std::fs::write(path, &gg).unwrap();
    }

    /// `n` token ids from `seed`, past the control tokens.
    fn prompt(n: usize, seed: u32) -> Vec<u32> { (0..n as u32).map(|i| 100 + (i * 7919 + seed) % 20000).collect() }

    /// The token after `first` and the `n - 1` greedy steps after it.
    fn greedy(gm: &mut GpuModel, first: &[f32], n: usize) -> Vec<u32> {
        let mut t = crate::ops::argmax(first) as u32;
        let mut out = vec![];
        for _ in 0..n { out.push(t); t = crate::ops::argmax(&gm.step(t).unwrap()) as u32; }
        out
    }

    /// `greedy` through `step_greedy` (the argmax on the GPU), the decode of `generate` and `bench`.
    fn greedy_gpu(gm: &mut GpuModel, first: &[f32], n: usize) -> Vec<u32> {
        let mut t = crate::ops::argmax(first) as u32;
        let mut out = vec![];
        for _ in 0..n { out.push(t); t = gm.step_greedy(t).unwrap(); }
        out
    }

    /// A greedy decode on the GPU's argmax past the K/V the prompt reserved grows the slot (`verify_greedy` had no
    /// `kv_need` and wrote past the cap) and decodes what `step` does.
    #[test]
    fn greedy_decode_grows_past_the_prompt_reserve() {
        with_growing_slot("greedy_decode_grows_past_the_prompt_reserve", |gm| {
            let (p, n) = (prompt(700, 1), 400);
            let first = gm.prefill(&p).unwrap();
            let reserved = gm.kv_cap[0];
            assert!(p.len() + n > reserved, "the decode stays inside the {reserved} rows the prompt reserved");
            let got = greedy_gpu(gm, &first, n);
            assert!(gm.kv_cap[0] >= p.len() + n - 1, "cap {} after {} positions", gm.kv_cap[0], gm.pos);
            gm.reset().unwrap();
            let again = gm.prefill(&p).unwrap();
            assert_eq!(first, again);
            let want = greedy(gm, &again, n);
            let at = got.iter().zip(&want).position(|(a, b)| a != b);
            eprintln!("greedy_decode_grows_past_the_prompt_reserve: cap {reserved} -> grown; step_greedy and step part at {at:?}");
            assert_eq!(got, want, "step_greedy past the reserve decodes other tokens than step");
            gm.reset().unwrap();
        });
    }

    /// `reset` gives a grown slot's K/V back: the caches return to `kv0` positions and read zero, and the same prompt
    /// after it computes the bits it did before the shrink (also the control that the next test's bitwise
    /// comparison relies on).
    #[test]
    fn reset_shrinks_a_grown_slot() {
        with_growing_slot("reset_shrinks_a_grown_slot", |gm| {
            let (p, kv0) = (prompt(700, 0), gm.kv0);
            let first = gm.prefill(&p).unwrap();
            let grown = gm.kv_cap[0];
            assert!(grown > kv0 && grown >= p.len(), "cap {grown} after {} tokens", p.len());
            let lens: Vec<usize> = attn_kv(gm).iter().map(Vec::len).collect();
            gm.reset().unwrap();
            assert_eq!(gm.kv_cap[0], kv0);
            assert!(gm.pos == 0 && gm.saved_ids.is_empty() && gm.sys.is_none());
            for (i, (b, n)) in attn_kv(gm).iter().zip(&lens).enumerate() {
                assert_eq!(b.len(), n / grown * kv0, "buffer {i}");
                assert!(b.iter().all(|&x| x == 0), "buffer {i} is not zeroed");
            }
            let again = gm.prefill(&p).unwrap();
            assert_eq!(gm.kv_cap[0], grown);
            let diff = first.iter().zip(&again).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            eprintln!("reset_shrinks_a_grown_slot: max |dlogit| before and after the shrink {diff}");
            assert!(first == again, "the prompt after the shrink computes other logits (max diff {diff})");
        });
    }

    /// The serve flow of a reused prefix: a slot's state is saved at a grown K/V cap, another prompt parks it and
    /// resets the slot (which shrinks its K/V to `kv0`), and the first prompt again takes it back (`unpark` regrows
    /// the K/V and copies the parked rows in). The restored rows, the logits and 16 greedy tokens are those of the
    /// slot before it shrank.
    #[test]
    fn unpark_regrows_a_shrunk_slot() {
        with_growing_slot("unpark_regrows_a_shrunk_slot", |gm| {
            gm.cache_ram = 4 << 30;
            let resident = gm.cache.as_ref().map(|c| c.resident_count());
            let (p, q, kv0) = (prompt(700, 0), prompt(40, 5), gm.kv0);
            let k = p.len() - 1;
            let rows = |gm: &GpuModel| -> Vec<Vec<u8>> { let cap = gm.kv_cap[0]; attn_kv(gm).into_iter().map(|b| b[..b.len() / cap * k].to_vec()).collect() };
            let (l0, reused) = gm.prefill_cached(&p, 0, k).unwrap();
            let grown = gm.kv_cap[0];
            assert!(reused == 0 && grown > kv0, "reused {reused}, cap {grown}");
            let kv_want = rows(gm);
            let want = greedy(gm, &l0, 16);
            // Another prompt parks P's state and resets the slot.
            let (_, reused) = gm.prefill_cached(&q, 0, q.len() - 1).unwrap();
            assert_eq!(reused, 0);
            assert_eq!(gm.kv_cap[0], kv0, "the reset did not shrink the slot");
            assert!(gm.parked.len() == 1 && gm.parked[0].ids == p[..k], "P's state is not parked");
            // P again: its parked state comes back into the regrown K/V.
            let (l1, reused) = gm.prefill_cached(&p, 0, k).unwrap();
            assert_eq!(reused, k, "P's state was not taken back");
            assert_eq!(gm.kv_cap[0], grown);
            for (i, (a, b)) in rows(gm).iter().zip(&kv_want).enumerate() { assert!(a == b, "K/V buffer {i}: the restored rows differ"); }
            let diff = l0.iter().zip(&l1).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            eprintln!("unpark_regrows_a_shrunk_slot: max |dlogit| of the never-shrunk and the unparked slot {diff}");
            assert!(l0 == l1, "the unparked slot computes other logits (max diff {diff})");
            assert_eq!(greedy(gm, &l1, 16), want);
            assert_eq!(gm.cache.as_ref().map(|c| c.resident_count()), resident, "experts were released: placement changed");
        });
    }

    /// A slot whose K/V cannot grow past `fail` positions keeps a sliding window and decodes on. Its reference is the
    /// same prompt on a slot that holds every position and attends through the same window (`kv_win` set by hand,
    /// nothing dropped): the windowed slot must give the same greedy tokens. The prompt is long enough that the QSA
    /// indexer selects blocks inside the window, and the decode slides the window again. Also prints where a fresh
    /// slot given only the window's last positions parts from it: that is not a sliding window of a model with
    /// stacked attention and DeltaNet layers (the window's first K/V rows saw the positions before it), so it is
    /// reported, not asserted.
    #[test]
    fn a_slot_that_cannot_grow_slides_its_window() {
        with_growing_slot_ctx("a_slot_that_cannot_grow_slides_its_window", 8192, |gm| {
            use std::sync::atomic::Ordering::Relaxed;
            // 7020 positions end the prefill 21 rows short of the cap the window gets (4096), so the decode slides too.
            let (p, n, fail) = (prompt(7020, 3), 40, 5632);
            let deltas = gm.layers.iter().filter(|l| matches!(l.mixer, super::Mixer::Delta { .. })).count();
            super::KV_FAIL_ABOVE.store(fail, Relaxed);
            // Without STRATA_KV_WINDOW the out-of-VRAM error stays.
            gm.kv_window_on = false;
            let off = gm.prefill(&p);
            gm.reset().unwrap();
            gm.kv_window_on = true;
            let first = gm.prefill(&p);
            super::KV_FAIL_ABOVE.store(usize::MAX, Relaxed);
            let off = off.err().expect("the slot opened a window without STRATA_KV_WINDOW");
            assert!(off.chain().any(|c| c.to_string().contains("no VRAM to grow")), "{off:#}");
            let first = first.unwrap();
            let (cap, w, drop) = (gm.kv_cap[0], gm.kv_win[0], gm.kv_drop[0]);
            eprintln!("windowed: cap {cap}, window {w}, dropped {drop} of {} positions; {deltas} DeltaNet layers", p.len());
            assert!(cap <= fail && w > 0 && w == cap - gm.kv_slack() && drop > 0, "no window: cap {cap}, window {w}, drop {drop}");
            let got = greedy_gpu(gm, &first, n);
            assert!(gm.kv_drop[0] > drop, "the decode did not slide the window (drop {drop})");
            // The last decode step's cell list (row 0, the last QSA layer): selective, and every cell inside the window.
            // A model without QSA (e.g. a dense test model) has no cell list to check.
            if let Some(q) = gm.qsa.as_ref() {
                let row = gm.pos - 1 - gm.kv_drop[0];
                let sel = gm.gpu.get::<i32>(&q.sel, 0, q.sst).unwrap();
                assert!(sel[0] >= 0, "the decode attended its window densely: QSA never selected");
                let cells = &sel[1..1 + sel[0] as usize];
                assert!(cells.iter().all(|&c| c as usize + w > row && c as usize <= row), "a QSA cell outside rows {} ..= {row}: {cells:?}", row + 1 - w);
            }
            // The reference: every position in the cache, the same window.
            gm.reset().unwrap();
            gm.kv_need(0, p.len() + n).unwrap();
            gm.kv_win[0] = w;
            gm.gpu.graph_clear().unwrap();
            let l_ref = gm.prefill(&p).unwrap();
            assert_eq!(gm.kv_drop[0], 0);
            let diff = first.iter().zip(&l_ref).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            let want = greedy_gpu(gm, &l_ref, n);
            eprintln!("a_slot_that_cannot_grow_slides_its_window: max |dlogit| after the prompt, windowed vs reference {diff}");
            eprintln!("  windowed  {got:?}\n  reference {want:?}");
            assert_eq!(got, want, "the windowed slot decodes other tokens than the reference window");
            // A fresh slot on the last `w` positions only.
            gm.reset().unwrap();
            let l_fresh = gm.prefill(&p[p.len() - w..]).unwrap();
            let fresh = greedy_gpu(gm, &l_fresh, n);
            match got.iter().zip(&fresh).position(|(a, b)| a != b) {
                Some(i) => eprintln!("  fresh on the last {w} positions parts at step {i}: {fresh:?}"),
                None => eprintln!("  fresh on the last {w} positions gives the same {n} tokens"),
            }
            gm.reset().unwrap();
        });
    }

    /// Tiny CUDA fixture: greedy tree verification over a shared tree accepts the exact greedy draft path and its
    /// committed KV rows are bit-identical to sequential greedy stepping; a rejected sibling branch commits only its
    /// prefix and the continued decode matches sequential greedy.
    #[test]
    fn tree_greedy_matches_sequential_greedy_and_kv_commit_tiny_cuda() {
        use crate::spec_tree::{DraftSourceKind, DraftTree, TreeVerificationLayout, ROOT};
        let dir = std::env::temp_dir().join(format!("strata_tree_greedy_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let Some(bk_a) = cuda_test_backend() else { return };
        let Some(bk_b) = cuda_test_backend() else { return };
        let mut a = GpuModel::load(&m, bk_a, 64, 0, 0, 0).unwrap();
        let mut gm = GpuModel::load(&m, bk_b, 64, 0, 0, 0).unwrap();
        assert!(gm.tree_native_supported(), "tiny attention + CUDA must support native tree forward");
        assert!(gm.tree_capacity() >= 4);

        // Sequential reference: feed prefix [1,2], then root token 3 and two greedy drafts.
        for &t in &[1u32, 2] { a.step(t).unwrap(); }
        for &t in &[1u32, 2] { gm.step(t).unwrap(); }
        let root = 3u32;
        let t1 = a.step_greedy(root).unwrap();
        let t2 = a.step_greedy(t1).unwrap();
        let t3 = a.step_greedy(t2).unwrap();
        assert_eq!(a.pos, 5);
        let baseline_kv = attn_kv_used(&a, a.pos);

        let mut draft = DraftTree::new();
        let n1 = draft.add_child(ROOT, t1, 0.9, 1, DraftSourceKind::Small, 0).unwrap();
        let n2 = draft.add_child(n1, t2, 0.9, 1, DraftSourceKind::Small, 1).unwrap();
        let wrong_root = (t1 + 1) % m.cfg.n_vocab as u32;
        let _sib = draft.add_child(ROOT, wrong_root, 0.1, 1, DraftSourceKind::Small, 0).unwrap();
        let layout = TreeVerificationLayout::from_tree_with_capacity(&draft, root, draft.len(), gm.tree_capacity()).unwrap();
        let row_of = |node: u32| layout.node_ids.iter().position(|&n| n == node).unwrap();
        let out = gm.verify_tree_greedy(&layout).unwrap();
        assert!(out.native_tree_forward);
        assert_eq!(out.accepted_tokens, vec![t1, t2]);
        assert_eq!(out.committed_tokens, vec![root, t1, t2]);
        assert_eq!(out.committed_rows, vec![0, row_of(n1), row_of(n2)]);
        assert_eq!(out.next_token, t3);
        assert_eq!(out.committed_count, 3);
        assert_eq!(gm.pos, 5);
        assert_eq!(attn_kv_used(&gm, gm.pos), baseline_kv, "tree commit KV rows must equal sequential greedy");
        // Continued decode stays identical.
        assert_eq!(a.step_greedy(t3).unwrap(), gm.step_greedy(t3).unwrap());
        assert_eq!(attn_kv_used(&gm, gm.pos), attn_kv_used(&a, a.pos));

        // Rejected branch: wrong child under the first accepted draft emits t2 as bonus and commits only [root,t1].
        let Some(bk_c) = cuda_test_backend() else { return };
        let Some(bk_r) = cuda_test_backend() else { return };
        let mut gm2 = GpuModel::load(&m, bk_c, 64, 0, 0, 0).unwrap();
        let mut ref2 = GpuModel::load(&m, bk_r, 64, 0, 0, 0).unwrap();
        for &t in &[1u32, 2] { gm2.step(t).unwrap(); ref2.step(t).unwrap(); }
        assert_eq!(ref2.step_greedy(root).unwrap(), t1);
        assert_eq!(ref2.step_greedy(t1).unwrap(), t2);
        let mut rej = DraftTree::new();
        let rn1 = rej.add_child(ROOT, t1, 0.9, 1, DraftSourceKind::Small, 0).unwrap();
        let wrong_child = (t2 + 1) % m.cfg.n_vocab as u32;
        let _bad = rej.add_child(rn1, wrong_child, 0.5, 1, DraftSourceKind::Small, 1).unwrap();
        let layout2 = TreeVerificationLayout::from_tree_with_capacity(&rej, root, rej.len(), gm2.tree_capacity()).unwrap();
        let out2 = gm2.verify_tree_greedy(&layout2).unwrap();
        assert_eq!(out2.accepted_tokens, vec![t1]);
        assert_eq!(out2.committed_tokens, vec![root, t1]);
        assert_eq!(out2.next_token, t2);
        assert_eq!(gm2.pos, 4);
        let got_used = attn_kv_used(&gm2, gm2.pos);
        let want_used = attn_kv_used(&ref2, ref2.pos);
        for (bi, (gb, wb)) in got_used.iter().zip(&want_used).enumerate() {
            assert_eq!(gb.len(), wb.len(), "buffer {bi} length");
            if let Some(i) = gb.iter().zip(wb).position(|(x, y)| x != y) {
                let rb = gb.len() / 4;
                panic!("buffer {bi} differs at byte {i} (row {} within row byte {}): {} vs {}", i / rb.max(1), i % rb.max(1), gb[i], wb[i]);
            }
        }
        let next_a = ref2.step_greedy(t2).unwrap();
        let next_b = gm2.step_greedy(t2).unwrap();
        assert_eq!(next_a, next_b);
        assert_eq!(attn_kv_used(&gm2, gm2.pos), attn_kv_used(&ref2, ref2.pos));

        // Force the exact per-path fallback: identical accepted path, next token, position and committed KV state.
        let Some(bk_f) = cuda_test_backend() else { return };
        let Some(bk_g) = cuda_test_backend() else { return };
        let mut gm_fb = GpuModel::load(&m, bk_f, 64, 0, 0, 0).unwrap();
        let mut ref_fb = GpuModel::load(&m, bk_g, 64, 0, 0, 0).unwrap();
        for &t in &[1u32, 2] { gm_fb.step(t).unwrap(); ref_fb.step(t).unwrap(); }
        let t1f = ref_fb.step_greedy(root).unwrap();
        let t2f = ref_fb.step_greedy(t1f).unwrap();
        let t3f = ref_fb.step_greedy(t2f).unwrap();
        let mut dfb = DraftTree::new();
        let f1 = dfb.add_child(ROOT, t1f, 0.9, 1, DraftSourceKind::Small, 0).unwrap();
        dfb.add_child(f1, t2f, 0.9, 1, DraftSourceKind::Small, 1).unwrap();
        let lfb = TreeVerificationLayout::from_tree_with_capacity(&dfb, root, dfb.len(), gm_fb.tree_capacity()).unwrap();
        gm_fb.tree_force_fallback.set(true);
        assert!(!gm_fb.tree_native_supported());
        let out_fb = gm_fb.verify_tree_greedy(&lfb).unwrap();
        assert!(!out_fb.native_tree_forward);
        assert_eq!(out_fb.accepted_tokens, vec![t1f, t2f]);
        assert_eq!(out_fb.committed_tokens, vec![root, t1f, t2f]);
        assert_eq!(out_fb.next_token, t3f);
        assert_eq!(gm_fb.pos, 5);
        assert_eq!(attn_kv_used(&gm_fb, gm_fb.pos), attn_kv_used(&ref_fb, ref_fb.pos),
            "fallback committed KV must match sequential");
        assert_eq!(ref_fb.step_greedy(t3f).unwrap(), gm_fb.step_greedy(t3f).unwrap());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Capacity boundaries: layouts clamp to the runtime row capacity and a layout past `tree_capacity()` is rejected
    /// before any forward runs. Sampled target verification uses the eligibility check and the seeded target law.
    #[test]
    fn tree_capacity_boundaries_and_sampled_target_tiny_cuda() {
        use crate::spec_tree::{DraftSourceKind, DraftTree, TreeVerificationLayout, TreeRng, ROOT};
        let dir = std::env::temp_dir().join(format!("strata_tree_cap_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let Some(bk) = cuda_test_backend() else { return };
        let mut gm = GpuModel::load(&m, bk, 64, 0, 0, 0).unwrap();
        let cap = gm.tree_capacity();
        assert!(cap >= 2 && cap <= 64);

        // Clamped layout from a long chain stays within the requested runtime rows.
        let mut long = DraftTree::new();
        let mut parent = ROOT;
        for i in 0..40u32 {
            parent = long.add_child(parent, (i % 7 + 1) as u32, 0.9, 1, DraftSourceKind::Small, i as u64).unwrap();
        }
        let clamped = TreeVerificationLayout::from_tree_with_capacity(&long, 3, 40, 4).unwrap();
        assert!(clamped.len() <= 4, "clamped layout has {} rows", clamped.len());
        if cap < 40 {
            let big = TreeVerificationLayout::from_tree_with_capacity(&long, 3, 40, 64).unwrap();
            assert!(big.len() > cap);
            let err = gm.verify_tree_greedy(&big).unwrap_err().to_string();
            assert!(err.contains("capacity"), "expected capacity error, got {err}");
            assert_eq!(gm.pos, 0, "capacity rejection must not run a forward");
        }
        // A native forward with more rows than chain TMAX (17) succeeds when the runtime capacity allows it.
        if cap >= 20 {
            let Some(bk_big) = cuda_test_backend() else { return };
            let mut gmb = GpuModel::load(&m, bk_big, 64, 0, 0, 0).unwrap();
            for &t in &[1u32, 2] { gmb.step(t).unwrap(); }
            let mut wide = DraftTree::new();
            let mut first_child = 0u32;
            for tok in 0..7u32 {
                let id = wide.add_child(ROOT, tok, 0.5, 1, DraftSourceKind::Small, 0).unwrap();
                if tok == 0 { first_child = id; }
            }
            let mut p = first_child;
            for i in 0..12u32 {
                p = wide.add_child(p, i % 7, 0.5, 1, DraftSourceKind::Small, i as u64).unwrap();
            }
            assert_eq!(wide.len(), 20);
            let wide_layout = TreeVerificationLayout::from_tree_with_capacity(&wide, 3, wide.len(), cap).unwrap();
            assert!(wide_layout.len() > crate::cpu_worker::TMAX, "layout has {} rows", wide_layout.len());
            let out = gmb.verify_tree_greedy(&wide_layout).unwrap();
            assert!(out.native_tree_forward);
            assert_eq!(out.rows, wide_layout.len());
            assert_eq!(gmb.pos, 2 + out.committed_count);
        }

        // Sampled target verification: eligibility guard rejects unsupported controls; neutral sampling follows the
        // target-sampling-match law and commits its accepted path.
        for &t in &[1u32, 2] { gm.step(t).unwrap(); }
        gm.save_state().unwrap();
        let root = 3u32;
        let mut draft = DraftTree::new();
        for tok in 0..m.cfg.n_vocab as u32 {
            draft.add_child(ROOT, tok, 0.5, 1, DraftSourceKind::Small, 0).unwrap();
        }
        let layout = TreeVerificationLayout::from_tree_with_capacity(&draft, root, draft.len(), cap).unwrap();
        let mut bad_smp = crate::ops::Sampler { temp: 0.8, presence: 0.1, ..crate::ops::Sampler::greedy() };
        let err = gm.verify_tree_sampled_target(&layout, &bad_smp, 7).unwrap_err().to_string();
        assert!(err.contains("presence_penalty"), "expected eligibility error, got {err}");
        assert_eq!(gm.pos, 2, "ineligible sampled tree verification must not advance pos");
        bad_smp.presence = 0.0;
        let smp = crate::ops::Sampler { temp: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, ..crate::ops::Sampler::greedy() };
        // Root-only layout: the single emitted bonus token must equal sample_dist(root target, first uniform).
        let root_only = TreeVerificationLayout::from_tree_with_capacity(&DraftTree::new(), root, 1, cap).unwrap();
        let out0 = gm.verify_tree_sampled_target(&root_only, &smp, 7).unwrap();
        assert_eq!(out0.committed_count, 1);
        assert!(out0.accepted_tokens.is_empty());
        assert_eq!(out0.next_token, crate::ops::sample_dist(&out0.target_distributions[0], TreeRng::new(7).uniform()).unwrap());
        gm.restore_state().unwrap();
        let out = gm.verify_tree_sampled_target(&layout, &smp, 7).unwrap();
        assert_eq!(out.rows, layout.len());
        assert_eq!(out.committed_rows[0], 0);
        assert_eq!(out.committed_tokens[0], root);
        assert_eq!(out.committed_count, 1 + out.accepted_tokens.len());
        assert_eq!(gm.pos, 2 + out.committed_count);
        for dist in &out.target_distributions {
            let sum: f32 = dist.iter().map(|&(_, p)| p).sum();
            assert!((sum - 1.0).abs() < 1e-4, "target distribution sums to {sum}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Synthetic KLSB exact guard: sidecar-backed models require the exact backend and exact coverage of every Q4_0
    /// tensor and expert cache matrix; no lossy verifier fallback is accepted.
    #[test]
    fn tree_klsb_exact_guard_rejects_lossy_paths() {
        assert!(GpuModel::tree_klsb_guard_check(false, false, "hip", &["x".into()], &[0]).is_ok());
        let e = GpuModel::tree_klsb_guard_check(true, false, "hip", &[], &[]).unwrap_err().to_string();
        assert!(e.contains("exact KLSB") && e.contains("hip"), "{e}");
        let e = GpuModel::tree_klsb_guard_check(true, true, "cuda", &["blk.0.attn_q.weight".into()], &[]).unwrap_err().to_string();
        assert!(e.contains("blk.0.attn_q.weight") && e.contains("lossy"), "{e}");
        let e = GpuModel::tree_klsb_guard_check(true, true, "cuda", &[], &[3]).unwrap_err().to_string();
        assert!(e.contains("layer 3") && e.contains("lossy"), "{e}");
        assert!(GpuModel::tree_klsb_guard_check(true, true, "cuda", &[], &[]).is_ok());
    }

    /// Tiny qwen35 hybrid fixture: attention + DeltaNet tree verification runs end-to-end; greedy accepted path,
    /// committed KV rows, and committed DeltaNet/conv state are bit-identical to sequential greedy stepping.
    #[test]
    fn tree_greedy_matches_sequential_greedy_deltanet_tiny_cuda() {
        use crate::spec_tree::{DraftSourceKind, DraftTree, TreeVerificationLayout, ROOT};
        let dir = std::env::temp_dir().join(format!("strata_tree_delta_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny_qwen35.gguf");
        make_qwen35_tiny(&path);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        assert!(m.cfg.layers.iter().any(|&k| k == super::LayerKind::Delta) && m.cfg.layers.iter().any(|&k| k == super::LayerKind::Attn));
        let Some(bk_a) = cuda_test_backend() else { return };
        let Some(bk_b) = cuda_test_backend() else { return };
        let mut refm = GpuModel::load(&m, bk_a, 64, 0, 0, 0).unwrap();
        let mut gm = GpuModel::load(&m, bk_b, 64, 0, 0, 0).unwrap();
        assert!(gm.tree_native_supported(), "tiny hybrid attention+DeltaNet must support native tree forward");
        for &t in &[1u32, 2] { refm.step(t).unwrap(); gm.step(t).unwrap(); }
        let root = 3u32;
        let t1 = refm.step_greedy(root).unwrap();
        let t2 = refm.step_greedy(t1).unwrap();
        let t3 = refm.step_greedy(t2).unwrap();
        assert_eq!(refm.pos, 5);
        let want_states = delta_states(&refm);
        let want_kv = attn_kv_used(&refm, refm.pos);

        let mut draft = DraftTree::new();
        let n1 = draft.add_child(ROOT, t1, 0.9, 1, DraftSourceKind::Small, 0).unwrap();
        let _n2 = draft.add_child(n1, t2, 0.9, 1, DraftSourceKind::Small, 1).unwrap();
        let layout = TreeVerificationLayout::from_tree_with_capacity(&draft, root, draft.len(), gm.tree_capacity()).unwrap();
        let out = gm.verify_tree_greedy(&layout).unwrap();
        assert!(out.native_tree_forward);
        assert_eq!(out.accepted_tokens, vec![t1, t2]);
        assert_eq!(out.committed_tokens, vec![root, t1, t2]);
        assert_eq!(out.next_token, t3);
        assert_eq!(gm.pos, 5);
        assert_eq!(delta_states(&gm), want_states, "committed DeltaNet/conv state must match sequential greedy");
        assert_eq!(attn_kv_used(&gm, gm.pos), want_kv, "committed attention KV must match sequential greedy");
        // Continuation matches sequentially.
        assert_eq!(refm.step_greedy(t3).unwrap(), gm.step_greedy(t3).unwrap());
        assert_eq!(delta_states(&gm), delta_states(&refm));
        assert_eq!(attn_kv_used(&gm, gm.pos), attn_kv_used(&refm, refm.pos));

        // Forced exact per-path fallback on the attention+DeltaNet model (the path used for hybrid configs such as
        // hyper-connections/PLE/QSA): logits/acceptance and committed recurrent/KV state match sequential greedy.
        let Some(bk_f) = cuda_test_backend() else { return };
        let Some(bk_g) = cuda_test_backend() else { return };
        let mut gm_fb = GpuModel::load(&m, bk_f, 64, 0, 0, 0).unwrap();
        let mut ref_fb = GpuModel::load(&m, bk_g, 64, 0, 0, 0).unwrap();
        for &t in &[1u32, 2] { gm_fb.step(t).unwrap(); ref_fb.step(t).unwrap(); }
        let t1_fb = ref_fb.step_greedy(root).unwrap();
        let t2_fb = ref_fb.step_greedy(t1_fb).unwrap();
        let t3_fb = ref_fb.step_greedy(t2_fb).unwrap();
        let mut dfb = DraftTree::new();
        let fbn = dfb.add_child(ROOT, t1_fb, 0.9, 1, DraftSourceKind::Small, 0).unwrap();
        dfb.add_child(fbn, t2_fb, 0.9, 1, DraftSourceKind::Small, 1).unwrap();
        let lfb = TreeVerificationLayout::from_tree_with_capacity(&dfb, root, dfb.len(), gm_fb.tree_capacity()).unwrap();
        gm_fb.tree_force_fallback.set(true);
        let out_fb = gm_fb.verify_tree_greedy(&lfb).unwrap();
        assert!(!out_fb.native_tree_forward);
        assert_eq!(out_fb.accepted_tokens, vec![t1_fb, t2_fb]);
        assert_eq!(out_fb.next_token, t3_fb);
        assert_eq!(gm_fb.pos, 5);
        assert_eq!(delta_states(&gm_fb), delta_states(&ref_fb));
        assert_eq!(attn_kv_used(&gm_fb, gm_fb.pos), attn_kv_used(&ref_fb, ref_fb.pos));

        // Rejected child on a fresh pair: only the root is committed and the DeltaNet state equals one sequential step.
        let Some(bk_c) = cuda_test_backend() else { return };
        let Some(bk_d) = cuda_test_backend() else { return };
        let mut gm2 = GpuModel::load(&m, bk_c, 64, 0, 0, 0).unwrap();
        let mut ref2 = GpuModel::load(&m, bk_d, 64, 0, 0, 0).unwrap();
        for &t in &[1u32, 2] { gm2.step(t).unwrap(); ref2.step(t).unwrap(); }
        assert_eq!(ref2.step_greedy(root).unwrap(), t1);
        let mut rej = DraftTree::new();
        let wrong = (t1 + 1) % m.cfg.n_vocab as u32;
        rej.add_child(ROOT, wrong, 0.8, 1, DraftSourceKind::Small, 0).unwrap();
        let layout2 = TreeVerificationLayout::from_tree_with_capacity(&rej, root, rej.len(), gm2.tree_capacity()).unwrap();
        let out2 = gm2.verify_tree_greedy(&layout2).unwrap();
        assert_eq!(out2.accepted_tokens, Vec::<u32>::new());
        assert_eq!(out2.committed_tokens, vec![root]);
        assert_eq!(out2.next_token, t1);
        assert_eq!(gm2.pos, 3);
        assert_eq!(delta_states(&gm2), delta_states(&ref2));
        assert_eq!(attn_kv_used(&gm2, gm2.pos), attn_kv_used(&ref2, ref2.pos));
        assert_eq!(gm2.step_greedy(t1).unwrap(), ref2.step_greedy(t1).unwrap());
        assert_eq!(delta_states(&gm2), delta_states(&ref2));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Fused CUDA tree conv/DeltaNet scan kernels match the exact sequential per-DFS-row reference bit for bit on
    /// a branched synthetic tree (sibling branches share parent state slots).
    #[test]
    fn tree_fused_conv_deltanet_scan_bit_exact_tiny_cuda() {
        let Some(gpu) = cuda_test_backend() else { return };
        assert!(gpu.supports_fused_tree_scan());
        let (ch, kw, nrows) = (256usize, 4usize, 7usize);
        let depths: [i32; 7] = [0, 1, 2, 3, 1, 2, 1];
        let order: [i32; 7] = [0, 1, 2, 3, 4, 5, 6];
        let slots = 5usize;
        let mut seed = 7u32;
        let mut rnd = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); ((seed >> 8) % 2000) as f32 / 1000.0 - 1.0 };
        // --- conv tree ---
        let slot_f = (kw - 1) * ch;
        let qkv: Vec<f32> = (0..nrows * ch).map(|_| rnd()).collect();
        let w: Vec<f32> = (0..ch * kw).map(|_| rnd()).collect();
        let init: Vec<f32> = (0..slot_f).map(|_| rnd()).collect();
        let qkv_d = gpu.zeros::<f32>(nrows * ch).unwrap();
        let w_d = gpu.zeros::<f32>(ch * kw).unwrap();
        let y_f = gpu.zeros::<f32>(nrows * ch).unwrap();
        let y_r = gpu.zeros::<f32>(nrows * ch).unwrap();
        let st_f = gpu.zeros::<f32>(slots * slot_f).unwrap();
        let st_r = gpu.zeros::<f32>(slots * slot_f).unwrap();
        let ord_d = gpu.zeros::<i32>(nrows).unwrap();
        let dep_d = gpu.zeros::<i32>(nrows).unwrap();
        gpu.put(&qkv, &qkv_d, 0).unwrap();
        gpu.put(&w, &w_d, 0).unwrap();
        gpu.put(&init, &st_f, 0).unwrap();
        gpu.put(&init, &st_r, 0).unwrap();
        gpu.put(&order, &ord_d, 0).unwrap();
        gpu.put(&depths, &dep_d, 0).unwrap();
        let work = gpu.zeros::<f32>(slot_f).unwrap();
        let eps = 1e-6f32;
        for nn in [0usize, 2usize] {
            gpu.put(&init, &st_f, 0).unwrap();
            gpu.put(&init, &st_r, 0).unwrap();
            gpu.conv_silu_tree(qkv_d.addr(), st_f.addr(), w_d.addr(), y_f.addr(), ch, kw, nn, eps,
                ord_d.addr(), dep_d.addr(), nrows, slot_f).unwrap();
            for &r in &order {
                let i = r as usize;
                let d = depths[i] as usize;
                gpu.dtod(&st_r, d * slot_f * 4, &work, 0, slot_f * 4).unwrap();
                gpu.conv_silu(qkv_d.addr() + 4 * (i * ch) as u64, work.addr(), w_d.addr(),
                    y_r.addr() + 4 * (i * ch) as u64, ch, kw, nn, eps).unwrap();
                gpu.dtod(&work, 0, &st_r, (d + 1) * slot_f * 4, slot_f * 4).unwrap();
            }
            gpu.sync().unwrap();
            let yf = gpu.get::<f32>(&y_f, 0, nrows * ch).unwrap();
            let yr = gpu.get::<f32>(&y_r, 0, nrows * ch).unwrap();
            assert_eq!(yf.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                yr.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "conv tree outputs differ (nn={nn})");
            let sf = gpu.get::<f32>(&st_f, 0, slots * slot_f).unwrap();
            let sr = gpu.get::<f32>(&st_r, 0, slots * slot_f).unwrap();
            assert_eq!(sf.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                sr.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "conv tree states differ (nn={nn})");
        }
        // --- DeltaNet tree ---
        let (dk, nk, nv, dv) = (64usize, 1usize, 2usize, 64usize);
        let state_f = nv * dv * dk;
        let inner = nv * dv;
        let ych = inner + 2 * nk * dk;
        let y: Vec<f32> = (0..nrows * ych).map(|_| rnd()).collect();
        let beta: Vec<f32> = (0..nrows * nv).map(|_| rnd() * 0.5 + 0.5).collect();
        let g: Vec<f32> = (0..nrows * nv).map(|_| rnd() * 0.5).collect();
        let dt_bias: Vec<f32> = (0..nv).map(|_| rnd()).collect();
        let a: Vec<f32> = (0..nv).map(|_| rnd().abs() + 0.1).collect();
        let init_s: Vec<f32> = (0..state_f).map(|_| rnd()).collect();
        let y_d = gpu.zeros::<f32>(nrows * ych).unwrap();
        let b_d = gpu.zeros::<f32>(nrows * nv).unwrap();
        let g_d = gpu.zeros::<f32>(nrows * nv).unwrap();
        let dtb_d = gpu.zeros::<f32>(nv).unwrap();
        let a_d = gpu.zeros::<f32>(nv).unwrap();
        let o_f = gpu.zeros::<f32>(nrows * inner).unwrap();
        let o_r = gpu.zeros::<f32>(nrows * inner).unwrap();
        let ss_f = gpu.zeros::<f32>(slots * state_f).unwrap();
        let ss_r = gpu.zeros::<f32>(slots * state_f).unwrap();
        gpu.put(&y, &y_d, 0).unwrap();
        gpu.put(&beta, &b_d, 0).unwrap();
        gpu.put(&g, &g_d, 0).unwrap();
        gpu.put(&dt_bias, &dtb_d, 0).unwrap();
        gpu.put(&a, &a_d, 0).unwrap();
        gpu.put(&init_s, &ss_f, 0).unwrap();
        gpu.put(&init_s, &ss_r, 0).unwrap();
        let swork = gpu.zeros::<f32>(state_f).unwrap();
        let scale = 1.0 / (dk as f32).sqrt();
        gpu.deltanet_tree(y_d.addr(), ss_f.addr(), b_d.addr(), g_d.addr(), dtb_d.addr(), a_d.addr(), o_f.addr(),
            nk, nv, true, dk, dv, scale, ych, state_f, ord_d.addr(), dep_d.addr(), nrows).unwrap();
        for &r in &order {
            let i = r as usize;
            let d = depths[i] as usize;
            gpu.dtod(&ss_r, d * state_f * 4, &swork, 0, state_f * 4).unwrap();
            gpu.deltanet(y_d.addr() + 4 * (i * ych) as u64, swork.addr(),
                b_d.addr() + 4 * (i * nv) as u64, g_d.addr() + 4 * (i * nv) as u64,
                dtb_d.addr(), a_d.addr(), o_r.addr() + 4 * (i * inner) as u64,
                nk, nv, true, dk, dv, scale, 1, ych, 0, 0).unwrap();
            gpu.dtod(&swork, 0, &ss_r, (d + 1) * state_f * 4, state_f * 4).unwrap();
        }
        gpu.sync().unwrap();
        let of = gpu.get::<f32>(&o_f, 0, nrows * inner).unwrap();
        let or = gpu.get::<f32>(&o_r, 0, nrows * inner).unwrap();
        assert_eq!(of.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            or.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "DeltaNet tree outputs differ");
        let sf = gpu.get::<f32>(&ss_f, 0, slots * state_f).unwrap();
        let sr = gpu.get::<f32>(&ss_r, 0, slots * state_f).unwrap();
        assert_eq!(sf.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            sr.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "DeltaNet tree states differ");
    }

    /// MoE tree forward above chain TMAX (20 layout rows) exercises the enlarged row buffers and the CPU expert
    /// worker mailbox capacity; greedy verification matches sequential greedy over the same 20-token chain.
    #[test]
    fn tree_moe_rows_above_tmax_match_sequential_greedy_tiny_cuda() {
        use crate::spec_tree::{DraftSourceKind, DraftTree, TreeVerificationLayout, ROOT};
        let dir = std::env::temp_dir().join(format!("strata_tree_moe_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny_moe.gguf");
        make_qwen3moe_tiny(&path);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        assert!(m.cfg.is_moe());
        let Some(bk_a) = cuda_test_backend() else { return };
        let Some(bk_b) = cuda_test_backend() else { return };
        let mut refm = GpuModel::load(&m, bk_a, 64, 0, 0, 0).unwrap();
        let mut gm = GpuModel::load(&m, bk_b, 64, 0, 0, 0).unwrap();
        assert!(gm.tree_native_supported());
        for &t in &[1u32, 2] { refm.step(t).unwrap(); gm.step(t).unwrap(); }
        let root = 3u32;
        let drafts_len = 19usize;
        let mut seq = Vec::with_capacity(drafts_len + 1);
        let mut t = root;
        for _ in 0..drafts_len { t = refm.step_greedy(t).unwrap(); seq.push(t); }
        let next_want = refm.step_greedy(t).unwrap();
        assert_eq!(refm.pos, 2 + 1 + drafts_len);
        let mut draft = DraftTree::new();
        let mut parent = ROOT;
        for (i, &tok) in seq.iter().enumerate() {
            parent = draft.add_child(parent, tok, 0.9, 1, DraftSourceKind::Small, i as u64).unwrap();
        }
        let layout = TreeVerificationLayout::from_tree_with_capacity(&draft, root, draft.len(), gm.tree_capacity()).unwrap();
        assert_eq!(layout.len(), 1 + drafts_len);
        assert!(layout.len() > crate::cpu_worker::TMAX);
        let out = gm.verify_tree_greedy(&layout).unwrap();
        assert!(out.native_tree_forward);
        assert_eq!(out.rows, layout.len());
        assert_eq!(out.accepted_tokens, seq);
        assert_eq!(out.next_token, next_want);
        assert_eq!(gm.pos, 2 + 1 + drafts_len);
        assert_eq!(refm.step_greedy(next_want).unwrap(), gm.step_greedy(next_want).unwrap());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Tiny qwen4exp PLE model through the CUDA offload path: prompt chunks (fixed/double prefill buffers, side-stream
    /// copies), decode graph capture/replay with parity-keyed fixed buffers, and bit parity with the legacy synchronous
    /// PLE upload path (multi-PLE layers 1 and 2, hyper-connections, QSA). Skips cleanly without a CUDA device.
    #[test]
    fn qwen4exp_ple_gpu_offload_prefill_graph_replay_and_legacy_parity() {
        let _guard = super::PREFILL_ENV_LOCK.lock().unwrap();
        let dir = std::env::temp_dir().join(format!("strata-ple-gpu-offload-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ple.gguf");
        crate::model::tests::make_qwen4exp_gpu_fixture(&path);
        let g = Gguf::open(&path).unwrap();
        let mut m = Model::load(&g).unwrap();
        // Exercise the pinned/UVA gather tier (host slab + direct row gather) in addition to offload parity.
        m.set_ple_pin_bytes(64 << 20);
        let make = || match crate::cuda::Gpu::new(0) {
            Ok(g) => Some(Box::new(g) as Box<dyn crate::backend::Backend>),
            Err(e) if e.chain().any(|c| c.to_string() == "CUDA init") => {
                eprintln!("CUDA init: {e:#}; skipping PLE GPU offload test");
                None
            }
            Err(e) => panic!("CUDA device 0: {e:#}"),
        };
        let Some(bk) = make() else { let _ = std::fs::remove_dir_all(&dir); return; };
        let mut gm = GpuModel::load(&m, bk, 128, 16, 0, 0).unwrap();
        assert!(gm.ple_gpu.is_some(), "CUDA PLE offload staging should be active");
        let prompt: Vec<u32> = (0..40).map(|i| (i % 7 + 1) as u32).collect();
        let steps: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5];
        let run = |gm: &mut GpuModel| -> (Vec<u32>, Vec<Vec<u32>>) {
            let prefill = gm.prefill(&prompt).unwrap();
            let mut outs = vec![prefill.iter().map(|v| v.to_bits()).collect::<Vec<_>>()];
            for &t in &steps {
                let l = gm.step(t).unwrap();
                outs.push(l.iter().map(|v| v.to_bits()).collect());
            }
            (outs[0].clone(), outs)
        };
        let (_first, bits1) = run(&mut gm);
        // Reset parity and graphs: replayed graph captures must reproduce the exact bits with new PLE inputs.
        gm.reset().unwrap();
        assert!(gm.ple_gpu.is_some());
        let (_first2, bits2) = run(&mut gm);
        assert_eq!(bits1, bits2, "PLE decode graph replay changed logits");

        // Legacy synchronous PLE upload path on an identical tiny fixture: same prefill chunks and decode bits.
        let Some(bk2) = make() else { let _ = std::fs::remove_dir_all(&dir); return; };
        let mut gm_legacy = GpuModel::load(&m, bk2, 128, 16, 0, 0).unwrap();
        gm_legacy.clear_ple_offload_for_test();
        assert!(gm_legacy.ple_gpu.is_none());
        let (_first_l, bits_l) = run(&mut gm_legacy);
        assert_eq!(bits1, bits_l, "GPU PLE offload path differs from legacy upload path");
        // Direct pinned/UVA gather hook: exact byte copy from a mapped pinned slab with per-row offsets.
        {
            let off = gm.gpu.ple_offload().unwrap().expect("CUDA PleOffload");
            let mut host = off.alloc_pinned(32).unwrap().expect("pinned host slab");
            let src: Vec<u8> = (0..32u8).map(|i| i.wrapping_mul(7).wrapping_add(3)).collect();
            host.as_mut_slice().copy_from_slice(&src);
            let dst = gm.gpu.zeros::<u8>(16).unwrap();
            // `alloc` zeroes via a memset on the main stream, but the gather kernel runs on
            // the offload side stream with no fence against it: the memset can land after the
            // kernel and the readback sees zeros (flaky on both profiles, Pass 34). Sync the
            // main stream so the zero-fill completes before the gather is queued.
            gm.gpu.sync().unwrap();
            let ok = off.gather_pinned_to_slot(host.device_addr(), &[16, 0], 8, &dst, 0, 0).unwrap();
            assert!(ok, "CUDA pinned gather must queue");
            off.wait_slot(0).unwrap();
            gm.gpu.sync().unwrap();
            let got = gm.gpu.get::<u8>(&dst, 0, 16).unwrap();
            let mut want = Vec::new();
            want.extend_from_slice(&src[16..24]);
            want.extend_from_slice(&src[0..8]);
            assert_eq!(got, want, "pinned gather did not copy exact row bytes");
        }
        // Decode/verify hot rows resolve to a pinned gather plan once the pinned cache is warm.
        let mut prev = gm.ple_prev;
        let (plan, _) = m.ple_batch_gather(&mut prev, &[steps[0]]);
        assert!(plan.is_some(), "warm pinned rows must produce a direct gather plan");
        let plan = plan.unwrap();
        assert!(!plan.offsets.is_empty() && plan.offsets.iter().all(|&o| (o as usize) < 64 << 20));
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn solospec_test_lora(layer: usize, module: &str, in_dim: usize, out_dim: usize, rank: usize) -> crate::solospec::DraftLoraFactor {
        let a: Vec<f32> = (0..rank * in_dim).map(|i| ((i * 17 + 5) % 23) as f32 * 0.01 - 0.11).collect();
        let b: Vec<f32> = (0..out_dim * rank).map(|i| ((i * 11 + 3) % 19) as f32 * 0.01 - 0.09).collect();
        crate::solospec::DraftLoraFactor {
            layer, gguf_module: module.into(), gguf_tensor: format!("blk.{layer}.{module}.weight"),
            rank, in_dim, out_dim, scale: 0.75, a, b,
        }
    }

    #[test]
    fn solospec_gpu_draft_forward_matches_cpu_reference_tiny_cuda() {
        use crate::model::State;
        let dir = std::env::temp_dir().join(format!("strata_solo_gpu_draft_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // 1. Attention-only tiny qwen3: GPU draft forward (no adapter and with attn_q/ffn_gate/ffn_down LoRA)
        // matches the CPU reference within f32 tolerance; committed KV, state and verifier bits are untouched.
        let path = dir.join("qwen3.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        assert!(m.solospec_draft_support().is_ok());
        let draft = crate::solospec::DraftLora { factors: vec![
            solospec_test_lora(0, "attn_q", 64, 64, 2),
            solospec_test_lora(0, "ffn_gate", 64, 64, 2),
            solospec_test_lora(0, "ffn_down", 64, 64, 2),
        ] };
        let mut st = State::new(&m.cfg);
        for &t in &[1u32, 2] { let _ = m.step(&mut st, t); }
        let cpu_plain = m.draft_block_forward(None, &st, 3, 4, None, 7).unwrap();
        let cpu_lora = m.draft_block_forward(Some(&draft), &st, 3, 4, None, 7).unwrap();
        let Some(bk) = cuda_test_backend() else { return; };
        let Some(bk_ref) = cuda_test_backend() else { return; };
        let mut gm = GpuModel::load(&m, bk, 64, 0, 0, 0).unwrap();
        let mut gm_ref = GpuModel::load(&m, bk_ref, 64, 0, 0, 0).unwrap();
        assert!(gm.solospec_gpu_draft_supported(), "tiny attention + CUDA supports GPU draft forward");
        for &t in &[1u32, 2] { let _ = gm.step(t).unwrap(); let _ = gm_ref.step(t).unwrap(); }
        let pos0 = gm.pos;
        let kv0 = attn_kv_used(&gm, gm.pos);
        let st0 = delta_states(&gm);
        let gpu_plain = gm.solospec_draft_forward_gpu(None, 3, 4, None, 7).unwrap();
        assert_eq!(gm.pos, pos0, "GPU draft forward must not advance pos");
        assert_eq!(attn_kv_used(&gm, gm.pos), kv0, "GPU draft forward corrupted committed KV rows");
        assert_eq!(delta_states(&gm), st0, "GPU draft forward corrupted recurrent state");
        let gpu_lora_dev = std::sync::Arc::new(gm.upload_solospec_draft_lora(&draft).unwrap());
        let gpu_lora = gm.solospec_draft_forward_gpu(Some(&gpu_lora_dev), 3, 4, None, 7).unwrap();
        assert_eq!(gm.pos, pos0);
        assert_eq!(attn_kv_used(&gm, gm.pos), kv0);
        assert_eq!(delta_states(&gm), st0);
        // Soft-carry masks feed masked rows; GPU matches the CPU reference logits/hidden within tolerance.
        let e0: Vec<f32> = (0..64).map(|i| ((i * 3) % 11) as f32 * 0.01 - 0.05).collect();
        let cpu_carry = m.draft_block_forward(Some(&draft), &st, 3, 4, Some(&[e0.clone(), vec![0.0; 64], vec![0.0; 64]]), 7).unwrap();
        let gpu_carry = gm.solospec_draft_forward_gpu(Some(&gpu_lora_dev), 3, 4,
            Some(&[e0.clone(), vec![0.0; 64], vec![0.0; 64]]), 7).unwrap();
        let mut max_h = 0f32;
        let mut max_l = 0f32;
        for (cpu, gpu) in [(&cpu_plain, &gpu_plain), (&cpu_lora, &gpu_lora), (&cpu_carry, &gpu_carry)] {
            assert_eq!(cpu.hidden.len(), gpu.hidden.len());
            assert_eq!(cpu.logits.len(), gpu.logits.len());
            for (r, (ch, gh)) in cpu.hidden.iter().zip(&gpu.hidden).enumerate() {
                assert_eq!(ch.len(), gh.len(), "hidden width row {r}");
                for (a, b) in ch.iter().zip(gh) {
                    let d = (a - b).abs();
                    max_h = max_h.max(d);
                    assert!(d <= 5e-2 + 5e-2 * a.abs(), "GPU draft hidden row {r} differs: cpu={a} gpu={b} diff={d}");
                }
            }
            for (r, (cl, gl)) in cpu.logits.iter().zip(&gpu.logits).enumerate() {
                assert_eq!(cl.len(), gl.len(), "logits width row {r}");
                for (a, b) in cl.iter().zip(gl) {
                    let d = (a - b).abs();
                    max_l = max_l.max(d);
                    assert!(d <= 2e-1 + 2e-1 * a.abs(), "GPU draft logits row {r} differ: cpu={a} gpu={b} diff={d}");
                }
            }
        }
        assert!(max_h.is_finite() && max_l.is_finite());
        eprintln!("solo gpu draft parity max_h={max_h} max_l={max_l}");
        // Compact fused device top-K/log-softmax path: same draft forward, only compact candidates on host.
        let k = 3usize;
        let eos: [u32; 1] = [6];
        let compact = gm.solospec_draft_forward_gpu_compact(Some(&gpu_lora_dev), 3, 4,
            Some(&[e0.clone(), vec![0.0; 64], vec![0.0; 64]]), 7, k, &eos).unwrap();
        assert_eq!(compact.ids.len(), 4);
        assert_eq!(compact.hidden.len(), 4);
        for row in 0..4 {
            let logits = &gpu_carry.logits[row];
            let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = logits.iter().map(|&v| (v - max).exp()).sum();
            let lse = max + sum.ln();
            let mut order: Vec<usize> = (0..logits.len())
                .filter(|&t| logits[t].is_finite() && t as u32 != 7 && !eos.contains(&(t as u32)))
                .collect();
            order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then_with(|| a.cmp(&b)));
            let want: Vec<u32> = order[..k].iter().map(|&t| t as u32).collect();
            assert_eq!(compact.ids[row], want, "compact GPU top-K ids differ in row {row}");
            let d_lse = (compact.lse[row] - lse).abs();
            assert!(d_lse <= 2e-3 + 2e-3 * lse.abs(), "compact GPU row {row} lse differs: cpu={lse} gpu={}", compact.lse[row]);
            for rank in 0..k {
                let want_lp = logits[want[rank] as usize] - lse;
                let got = compact.logprobs[row][rank];
                let d = (got - want_lp).abs();
                assert!(d <= 2e-3 + 2e-3 * want_lp.abs(),
                    "compact GPU row {row} rank {rank} lp differs: cpu={want_lp} gpu={got} diff={d}");
            }
            for (a, b) in compact.hidden[row].iter().zip(&gpu_carry.hidden[row]) {
                assert_eq!(a.to_bits(), b.to_bits(), "compact hidden must equal full GPU draft hidden row {row}");
            }
        }
        // CUDA graph replay parity: replay the recorded draft+top-K graph and compare with an uncaptured twin.
        gm_ref.set_draft_uncaptured_for_test(true);
        let ref_lora = std::sync::Arc::new(gm_ref.upload_solospec_draft_lora(&draft).unwrap());
        let catch = [vec![0.0f32; 64], vec![0.0f32; 64], vec![0.0f32; 64]];
        let uncaptured = gm_ref.solospec_draft_forward_gpu_compact(Some(&ref_lora), 3, 4,
            Some(&catch), 7, k, &eos).unwrap();
        let replay = gm.solospec_draft_forward_gpu_compact(Some(&gpu_lora_dev), 3, 4,
            Some(&catch), 7, k, &eos).unwrap();
        assert_eq!(replay.ids, uncaptured.ids, "draft graph replay top-K ids differ");
        assert_eq!(replay.lse.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            uncaptured.lse.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "draft graph replay lse differs");
        assert_eq!(replay.logprobs.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>(),
            uncaptured.logprobs.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>(), "draft graph replay lp differs");
        assert_eq!(replay.hidden.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>(),
            uncaptured.hidden.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>(), "draft graph replay hidden differs");
        assert_eq!(gm.pos, pos0);
        assert_eq!(attn_kv_used(&gm, gm.pos), kv0);
        assert_eq!(delta_states(&gm), st0);
        // The LoRA delta itself (lora - plain) must match between CPU and GPU references.
        for (i, ((cl, pl), (cg, pg))) in cpu_lora.logits[0].iter().zip(&cpu_plain.logits[0])
            .zip(gpu_lora.logits[0].iter().zip(&gpu_plain.logits[0])).enumerate() {
            let dc = cl - pl;
            let dg = cg - pg;
            assert!((dc - dg).abs() <= 2e-3 + 2e-2 * dc.abs(),
                "GPU draft LoRA delta differs at logit {i}: cpu={dc} gpu={dg}");
        }
        // Adapter deltas change the draft logits (non-baked, draft-only).
        let plain_bits = cpu_plain.logits[0].iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let lora_bits = cpu_lora.logits[0].iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_ne!(plain_bits, lora_bits, "draft LoRA delta must change draft logits");
        // Verifier bit-identical with draft adapter upload/run: next step logits equal a no-draft twin.
        let l_a = gm.step(3).unwrap();
        let l_b = gm_ref.step(3).unwrap();
        for (i, (a, b)) in l_a.iter().zip(&l_b).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "verifier logits after GPU draft forward differ at {i}");
        }
        // 2. Hybrid tiny qwen35 (DeltaNet + gated attention): cloned recurrent draft lane, committed state untouched.
        let path2 = dir.join("qwen35.gguf");
        make_qwen35_tiny(&path2);
        let g2 = Gguf::open(&path2).unwrap();
        let m2 = Model::load(&g2).unwrap();
        let mut st2 = State::new(&m2.cfg);
        let _ = m2.step(&mut st2, 1);
        let draft2 = crate::solospec::DraftLora { factors: vec![
            solospec_test_lora(0, "attn_qkv", 64, 256, 2),
            solospec_test_lora(0, "ssm_beta", 64, 2, 2),
            solospec_test_lora(0, "ssm_out", 128, 64, 2),
            solospec_test_lora(1, "attn_q", 64, 128, 2),
        ] };
        let cpu2 = m2.draft_block_forward(Some(&draft2), &st2, 2, 3, None, 7).unwrap();
        let Some(bk2) = cuda_test_backend() else { return; };
        let mut gm2 = GpuModel::load(&m2, bk2, 64, 0, 0, 0).unwrap();
        let _ = gm2.step(1).unwrap();
        let pos2 = gm2.pos;
        let kv2 = attn_kv_used(&gm2, gm2.pos);
        let ds2 = delta_states(&gm2);
        let dev2 = std::sync::Arc::new(gm2.upload_solospec_draft_lora(&draft2).unwrap());
        let gpu2 = gm2.solospec_draft_forward_gpu(Some(&dev2), 2, 3, None, 7).unwrap();
        assert_eq!(gm2.pos, pos2);
        assert_eq!(attn_kv_used(&gm2, gm2.pos), kv2, "qwen35 GPU draft corrupted committed KV rows");
        assert_eq!(delta_states(&gm2), ds2, "qwen35 GPU draft corrupted committed DeltaNet state");
        let (mut mh2, mut ml2) = (0f32, 0f32);
        for (r, (ch, gh)) in cpu2.hidden.iter().zip(&gpu2.hidden).enumerate() {
            for (a, b) in ch.iter().zip(gh) {
                let d = (a - b).abs();
                mh2 = mh2.max(d);
                assert!(d <= 5e-2 + 5e-2 * a.abs(), "qwen35 GPU draft hidden row {r} differs: cpu={a} gpu={b} diff={d}");
            }
        }
        for (r, (cl, gl)) in cpu2.logits.iter().zip(&gpu2.logits).enumerate() {
            for (a, b) in cl.iter().zip(gl) {
                let d = (a - b).abs();
                ml2 = ml2.max(d);
                assert!(d <= 2e-1 + 2e-1 * a.abs(), "qwen35 GPU draft logits row {r} differ: cpu={a} gpu={b} diff={d}");
            }
        }
        eprintln!("solo gpu qwen35 draft parity max_h={mh2} max_l={ml2}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// `STRATA_KV_HOST=N`: the KV cache of the attention layers from block N on lives in host RAM (mapped pinned
/// memory the GPU reads over PCIe), freeing VRAM for a longer context. `all` = every layer. `cpu_reads`: the CPU
/// decodes this layer's attention, so the cache must stay coherent with it; otherwise only the GPU reads it.
fn kv_alloc(gpu: &dyn Backend, il: usize, bytes: usize, cpu_reads: bool) -> anyhow::Result<Buf> {
    if !crate::host_attn::on_host(il) { gpu.alloc(bytes) }
    else if cpu_reads { gpu.alloc_host(bytes) }
    else { gpu.alloc_host_gpu_reads(bytes) }
}

//! CPU side of the expert split, without per-layer stream syncs. For each MoE layer the GPU writes routing ids,
//! weights, cache slots and (when some expert missed) the normed activation into host-mapped pinned memory, then
//! raises the layer's request flag (on CUDA a layer with no miss raises only its skip flag). This worker spins on the
//! flag, computes the missed experts with `cpu_moe`, writes their weighted sum back and raises the done flag, which the
//! GPU combine kernel waits on only if the layer missed.

use crate::model::Model;
use crate::backend::{Backend, Buf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Word offsets inside one layer's mailbox. Flags sit on separate cache lines.
pub const REQ: usize = 0;
/// Tokens in the request (1 for decode, up to `TMAX` for a multi-token verify).
pub const NTOK: usize = 1;
/// Raised instead of REQ, with no data, when no expert of the layer missed (CUDA only; Vulkan raises REQ).
pub const SKIP: usize = 2;
/// Vulkan: the combine's verdict on its wait (0 open, 1 the worker answered, 2 gave up; see mb_wait.glsl).
pub const VERDICT: usize = 8;
pub const DONE: usize = 16;
pub const IDS: usize = 32;

/// Most tokens one request may carry (1 current + up to 16 speculative draft tokens).
pub const TMAX: usize = 17;

/// `--tail-skip R`, 0 = off: a CPU expert that every token of a request ranks at R or lower is neither read nor
/// computed, and its weight is dropped (the other weights are not rescaled), as PolyStrata's route tail skip. Experts
/// in VRAM always run. Process-wide, like `crate::ctx_limit`: set before the model loads.
static TAIL_SKIP: AtomicUsize = AtomicUsize::new(0);
/// CPU expert picks the workers saw while `--tail-skip` was on, and how many of them they dropped.
static TAIL_PICKS: AtomicU64 = AtomicU64::new(0);
static TAIL_DROPPED: AtomicU64 = AtomicU64::new(0);

pub fn set_tail_skip(rank: usize) { TAIL_SKIP.store(rank, Ordering::Relaxed); }

/// Predicted-expert pre-stage counters (decode audit item 3): experts predicted from the previous
/// token's routing, how many of them the next token actually missed on (usefulness), and the bytes
/// enqueued/experts covered. Read with `prestage_stats`; residency/timing only.
static PRESTAGE_PREDICTED: AtomicU64 = AtomicU64::new(0);
static PRESTAGE_USEFUL: AtomicU64 = AtomicU64::new(0);
static PRESTAGE_BYTES: AtomicU64 = AtomicU64::new(0);
static PRESTAGE_EXPERTS: AtomicU64 = AtomicU64::new(0);
/// Wave 4 prestage accounting: prev-token-prediction useful/wasted enqueued bytes
/// (charged at consume), and the peek-actual class counted separately (its ranges
/// are confirmed misses from the next layer's mailbox, useful by construction).
static PRESTAGE_USEFUL_BYTES: AtomicU64 = AtomicU64::new(0);
static PRESTAGE_WASTED_BYTES: AtomicU64 = AtomicU64::new(0);
static PRESTAGE_PEEK_PREDICTED: AtomicU64 = AtomicU64::new(0);
static PRESTAGE_PEEK_USEFUL: AtomicU64 = AtomicU64::new(0);
/// Wave 4: CPU-missed expert uses the worker loop has served (per layer, tail-kept
/// misses). `expert_cache` polls this as its routing-event clock for event-triggered
/// adapt dispatch (see `serving_miss_uses`). Counted only on the tracked-prefetch
/// path (the shipping bounded path); the fits-RAM path keeps the cadence dispatch.
static SERVING_MISS_USES: AtomicU64 = AtomicU64::new(0);

/// (useful, predicted, enqueued bytes, enqueued experts) for prev-token predictions.
pub fn prestage_stats() -> (u64, u64, u64, u64) {
    (
        PRESTAGE_USEFUL.load(Ordering::Relaxed),
        PRESTAGE_PREDICTED.load(Ordering::Relaxed),
        PRESTAGE_BYTES.load(Ordering::Relaxed),
        PRESTAGE_EXPERTS.load(Ordering::Relaxed),
    )
}

/// Wave 4 prestage counters beyond the legacy tuple: peek-actual class and
/// prev-token-prediction useful/wasted enqueued bytes.
pub struct PrestageMore {
    pub peek_predicted: u64,
    pub peek_useful: u64,
    pub useful_bytes: u64,
    pub wasted_bytes: u64,
}

pub fn prestage_more_stats() -> PrestageMore {
    PrestageMore {
        peek_predicted: PRESTAGE_PEEK_PREDICTED.load(Ordering::Relaxed),
        peek_useful: PRESTAGE_PEEK_USEFUL.load(Ordering::Relaxed),
        useful_bytes: PRESTAGE_USEFUL_BYTES.load(Ordering::Relaxed),
        wasted_bytes: PRESTAGE_WASTED_BYTES.load(Ordering::Relaxed),
    }
}

/// Wave 5 predictor stand-down (mirrors the expert-cache oracle auto-suspend):
/// once >=32 MiB of prediction bytes have been measured at consume and the
/// useful ratio is below 50%, further prediction enqueues stop for the run —
/// wasted read-ahead bytes are bounded by the first measured window instead
/// of growing to GBs (wave 4: 4.65 GiB wasted against 2.69 GiB useful,
/// competing with demand faults and regressing generation throughput).
/// Hint-only: demand ranges fault inline exactly as before.
static PRESTAGE_SUSPENDED: AtomicBool = AtomicBool::new(false);

pub fn prestage_suspended() -> bool {
    PRESTAGE_SUSPENDED.load(Ordering::Relaxed)
}

fn prestage_admit() -> bool {
    if PRESTAGE_SUSPENDED.load(Ordering::Relaxed) {
        return false;
    }
    let useful = PRESTAGE_USEFUL_BYTES.load(Ordering::Relaxed);
    let wasted = PRESTAGE_WASTED_BYTES.load(Ordering::Relaxed);
    let total = useful.saturating_add(wasted);
    if total >= (32 << 20) && useful.saturating_mul(2) < total {
        PRESTAGE_SUSPENDED.store(true, Ordering::Relaxed);
        eprintln!("prestage: predictor suspended (useful {} B of {} B measured, ratio {:.1}% < 50% over >=32 MiB) [wave-5 waste bound; demand faults inline]",
            useful, total, 100.0 * useful as f64 / total as f64);
        return false;
    }
    true
}

/// CPU-missed expert uses served by the worker loop (wave-4 routing-event clock).
pub fn serving_miss_uses() -> u64 {
    SERVING_MISS_USES.load(Ordering::Relaxed)
}

/// Byte budget per prediction read-ahead batch (`STRATA_PRESTAGE_MAX_MB`, default 16 MiB;
/// wave 4 default was 64 MiB per layer, which let a mispredicting token flood the queue):
/// a prediction batch is truncated to the budget (hint semantics -- the demand path faults inline
/// exactly as before), so a mispredicting token can never flood the read-ahead queue. Demand batches
/// are never budgeted.
fn prestage_budget_bytes() -> usize {
    static BUDGET: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        let mb: usize = std::env::var("STRATA_PRESTAGE_MAX_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(16);
        mb.saturating_mul(1 << 20)
    })
}

/// Routing-words double buffer (decode audit item 5): the worker thread already reads each layer's
/// routing words out of the host-mapped mailbox to compute its experts; it drops a clone of those
/// words (ids|weights|slots + token count) into this seq-parity double buffer keyed by worker seq.
/// `after_experts` then records routing from ordinary RAM instead of re-reading the PCIe-mapped
/// mailbox per layer before the next launch. A slot miss (skipped layer, parity rotated, or
/// `STRATA_ROUTE_ASYNC=0`) falls back to the synchronous mailbox read, unchanged.
pub(crate) struct RoutingSnapShared {
    slots: Mutex<[SnapSlot; 2]>,
}

struct SnapSlot {
    seq: u32,
    layers: Vec<(usize, Vec<u32>, usize)>,
}

impl RoutingSnapShared {
    fn new() -> Self {
        RoutingSnapShared {
            slots: Mutex::new([
                SnapSlot { seq: 0, layers: Vec::new() },
                SnapSlot { seq: 0, layers: Vec::new() },
            ]),
        }
    }

    fn put(&self, seq: u32, il: usize, words: &[u32], nt: usize) {
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let slot = &mut slots[(seq as usize) % 2];
        if slot.seq != seq {
            slot.seq = seq;
            slot.layers.clear();
        }
        match slot.layers.iter_mut().find(|(l, _, _)| *l == il) {
            // Wave 3 (C): copy into the slot's existing buffer (keeps its capacity) instead
            // of allocating a fresh Vec per layer per token at the call site.
            Some(e) => {
                e.1.clear();
                e.1.extend_from_slice(words);
                e.2 = nt;
            }
            None => slot.layers.push((il, words.to_vec(), nt)),
        }
    }

    fn get(&self, seq: u32, il: usize) -> Option<(Vec<u32>, usize)> {
        let slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let slot = &slots[(seq as usize) % 2];
        if slot.seq != seq { return None; }
        slot.layers.iter().find(|(l, _, _)| *l == il).map(|(_, w, nt)| (w.clone(), *nt))
    }
}

/// Which picks of a request run. `v` is a mailbox's ids, weight bits and slots, `kt` words each, for tokens of `k`
/// picks (token t at t * k); slot -1 is an expert on the CPU (-2: the GPU reads it from host memory). A CPU pick is
/// dropped when its expert's best rank over the request's tokens is `rank` or lower (0-based within the token, by
/// weight, ties by position): in a verify window an expert one token needs runs for all of them. GPU picks, and every
/// pick at `rank` 0, are kept.
pub fn tail_keep(v: &[u32], kt: usize, k: usize, rank: usize) -> Vec<bool> {
    let mut keep = vec![true; kt];
    if rank == 0 { return keep; }
    let w = |j: usize| f32::from_bits(v[kt + j]);
    let cpu = |j: usize| v[2 * kt + j] as i32 == -1;
    let rank_of = |j: usize| { let t0 = j / k * k; (t0..t0 + k).filter(|&i| w(i) > w(j) || (w(i) == w(j) && i < j)).count() };
    let mut best = std::collections::HashMap::<u32, usize>::new();
    for j in (0..kt).filter(|&j| cpu(j)) {
        let r = rank_of(j);
        best.entry(v[j]).and_modify(|b| *b = (*b).min(r)).or_insert(r);
    }
    for j in (0..kt).filter(|&j| cpu(j)) { keep[j] = best[&v[j]] < rank; }
    keep
}

/// `tail_keep` with the rank in effect, counting the CPU picks it sees and drops.
#[allow(dead_code)] // kept API; the worker loop uses `tail_keep_into` (wave 3 (C))
pub(crate) fn tail_select(v: &[u32], kt: usize, k: usize) -> Vec<bool> {
    let rank = TAIL_SKIP.load(Ordering::Relaxed);
    let keep = tail_keep(v, kt, k, rank);
    if rank > 0 {
        let cpu = (0..kt).filter(|&j| v[2 * kt + j] as i32 == -1);
        let (picks, dropped) = cpu.fold((0, 0), |(p, d), j| (p + 1, d + u64::from(!keep[j])));
        TAIL_PICKS.fetch_add(picks, Ordering::Relaxed);
        TAIL_DROPPED.fetch_add(dropped, Ordering::Relaxed);
    }
    keep
}

/// Token `t`'s CPU picks that run, as (expert, weight), and whether it had any CPU pick at all. A token whose CPU
/// picks were all dropped still needs its result written, as zeros: the combine adds it whenever a slot missed.
fn cpu_picks(v: &[u32], kt: usize, k: usize, t: usize, keep: &[bool]) -> (Vec<(usize, f32)>, bool) {
    let cpu = |j: usize| v[2 * kt + j] as i32 == -1;
    let sel = (t * k..(t + 1) * k).filter(|&j| cpu(j) && keep[j]).map(|j| (v[j] as usize, f32::from_bits(v[kt + j]))).collect();
    (sel, (t * k..(t + 1) * k).any(cpu))
}

/// The end-of-run line for `--tail-skip`, when it was on and the CPU had experts to run.
pub fn tail_skip_report() -> Option<String> {
    let (picks, dropped) = (TAIL_PICKS.load(Ordering::Relaxed), TAIL_DROPPED.load(Ordering::Relaxed));
    (picks > 0).then(|| format!("tail skip: {dropped} of {picks} CPU expert picks dropped ({:.1}%)", 100.0 * dropped as f64 / picks as f64))
}

/// Per layer: ids, weights and slots for up to `ntok` tokens of `k` entries (token t at t * k; the three arrays are
/// each NTOK * k long), then `ntok` activations of `n` floats at `h` and `ntok` results at `y`.
pub struct Mailbox { pub k: usize, pub n: usize, pub h: usize, pub y: usize, pub p: usize, pub stride: usize, pub ntok: usize }

impl Mailbox {
    pub fn new(k: usize, n: usize) -> Mailbox {
        Self::with_capacity(k, n, TMAX)
    }

    /// Mailbox sized for a request of up to `ntok` tokens (tree verification can request more rows than `TMAX`).
    pub fn with_capacity(k: usize, n: usize, ntok: usize) -> Mailbox {
        let ntok = ntok.max(1);
        let h = (IDS + 3 * ntok * k).next_multiple_of(16);
        // y: per-token miss-output rows (ntok * k rows of n, routed order) for the canonical combine;
        // p: per-token miss partials (kept for the Vulkan combine, which reads those).
        let y = h + ntok * n;
        let p = y + ntok * k * n;
        Mailbox { k, n, h, y, p, stride: (p + ntok * n).next_multiple_of(16), ntok }
    }
}

/// Wave 3 (C): loop-buffer growth events (a grow is the only allocation a steady-state
/// serve should need; warm serves record zero). Counted at the reused-buffer sites below.
static WORKER_GROWTH: AtomicU64 = AtomicU64::new(0);

/// Worker loop buffer growth events since process start (steady state: flat).
pub fn worker_growth() -> u64 {
    WORKER_GROWTH.load(Ordering::Relaxed)
}

fn growth_bump(before_cap: usize, after_cap: usize) {
    if after_cap > before_cap {
        WORKER_GROWTH.fetch_add(1, Ordering::Relaxed);
    }
}

/// `tail_keep` into a reused buffer (wave 3 (C)): the rank-0 hot path is a resize+fill with
/// no allocation; the ranked path fills `out` directly (same HashMap best-rank table, same
/// writes) instead of allocating `tail_keep`'s Vec first.
pub fn tail_keep_into(out: &mut Vec<bool>, v: &[u32], kt: usize, k: usize, rank: usize) {
    let cap0 = out.capacity();
    out.resize(kt, true);
    if rank != 0 {
        let w = |j: usize| f32::from_bits(v[kt + j]);
        let cpu = |j: usize| v[2 * kt + j] as i32 == -1;
        let rank_of = |j: usize| { let t0 = j / k * k; (t0..t0 + k).filter(|&i| w(i) > w(j) || (w(i) == w(j) && i < j)).count() };
        let mut best = std::collections::HashMap::<u32, usize>::new();
        for j in (0..kt).filter(|&j| cpu(j)) {
            let r = rank_of(j);
            best.entry(v[j]).and_modify(|b| *b = (*b).min(r)).or_insert(r);
        }
        for j in (0..kt).filter(|&j| cpu(j)) { out[j] = best[&v[j]] < rank; }
    }
    growth_bump(cap0, out.capacity());
}

/// Sorted, deduped CPU-missed experts of a mailbox request (slot -1, optionally tail-kept),
/// into a reused buffer (wave 3 (C); same filter/sort/dedup as `missed_experts`).
/// `v` is ids/weights/slots for `kt` picks (`kt = k * ntok`).
fn missed_experts_into(out: &mut Vec<usize>, v: &[u32], kt: usize, keep: Option<&[bool]>) {
    out.clear();
    out.extend((0..kt)
        .filter(|&j| v[2 * kt + j] as i32 == -1 && keep.is_none_or(|keep| keep[j]))
        .map(|j| v[j] as usize));
    out.sort_unstable();
    out.dedup();
}

#[allow(dead_code)] // kept wrapper; the worker loop uses `missed_experts_into`
fn missed_experts(v: &[u32], kt: usize, keep: Option<&[bool]>) -> Vec<usize> {
    let mut missed = Vec::new();
    missed_experts_into(&mut missed, v, kt, keep);
    missed
}

/// Read-ahead ranges for `experts` of layer `il`, expert-outer (gate, up, down per expert)
/// so the issued reads lead with what demand claims first. Cached BF16 matrices are skipped;
/// tier-served experts enqueue an async tier warm instead of Q4+sidecar ranges (prefetching
/// those spans too would double-fault every miss and evict tier pages, Pass 63). Pure
/// residency hint: identical bytes with or without it.
#[allow(dead_code)] // kept wrapper; the worker loop uses `expert_ranges_into`/`_push`
fn expert_ranges(m: &Model, il: usize, experts: &[usize]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    expert_ranges_push(&mut out, m, il, experts);
    out
}

/// Append `expert_ranges`' ranges for `experts` to `out` (wave 3 (C): no per-expert /
/// per-matrix intermediate Vecs, and the caller reuses one buffer across layers). Same
/// ranges in the same order, same tier-warm side effects per expert.
fn expert_ranges_push(out: &mut Vec<(usize, usize)>, m: &Model, il: usize, experts: &[usize]) {
    let cap0 = out.capacity();
    for &e in experts {
        for s in ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"] {
            let Ok(t) = m.w.layer(il, s) else { continue };
            let mat = t.expert(e, m.cfg.n_expert);
            let n_elems = mat.rows * mat.cols;
            let ks = m.klsb_slice(&mat);
            if ks.as_ref().is_some_and(|ks| ks.expert_cached(n_elems)) {
                continue;
            }
            if ks.as_ref().is_some_and(|ks| crate::klsb::packed::tier_serves(ks.entry.entry_index, ks.elem_base)) {
                let ks = ks.as_ref().unwrap();
                crate::klsb::packed::tier_warm_enqueue(ks.entry.entry_index, ks.elem_base);
                continue;
            }
            out.push((mat.data.as_ptr() as usize, mat.data.len()));
            if let Some(ks) = &ks
                && let Some((rec, idx)) = ks.expert_sidecar_ranges(n_elems)
            {
                if rec.1 > 0 { out.push(rec); }
                if idx.1 > 0 { out.push(idx); }
            }
        }
    }
    growth_bump(cap0, out.capacity());
}

fn expert_ranges_into(out: &mut Vec<(usize, usize)>, m: &Model, il: usize, experts: &[usize]) {
    out.clear();
    expert_ranges_push(out, m, il, experts);
}

pub struct CpuWorker {
    _mem: Buf,
    host: usize,
    /// Device address of the mailboxes (layer `il` at `dev + 4 * il * layout.stride`).
    pub dev: u64,
    pub layout: Mailbox,
    seq: u32,
    layers: Vec<usize>,
    tx: Option<mpsc::Sender<u32>>,
    /// Routing-words double buffer filled by the worker thread (see `RoutingSnapShared`).
    snap: Arc<RoutingSnapShared>,
    stop: Arc<AtomicBool>,
    busy_ns: Arc<AtomicU64>,
    thread: Option<JoinHandle<()>>,
}

impl CpuWorker {
    /// Mailboxes cover layers up to the largest of `moe_layers`. Safety: `m` must outlive the worker (it is joined on drop).
    pub fn new(m: &Model, gpu: &dyn Backend, moe_layers: Vec<usize>) -> anyhow::Result<CpuWorker> {
        Self::new_with_capacity(m, gpu, moe_layers, TMAX)
    }

    /// `new` with mailbox and CPU scratch capacity for up to `ntok_max` tokens per request (chain verify
    /// keeps `TMAX`; CUDA tree verification sizes this to its configured tree row capacity).
    pub fn new_with_capacity(m: &Model, gpu: &dyn Backend, moe_layers: Vec<usize>, ntok_max: usize) -> anyhow::Result<CpuWorker> {
        let ntok_max = ntok_max.max(1);
        let c = &m.cfg;
        let layout = Mailbox::with_capacity(c.n_expert_used, c.n_embd, ntok_max);
        let len = layout.stride * moe_layers.iter().max().map_or(0, |&il| il + 1);
        let (mem, host) = gpu.host_mailbox(len)?;
        let (host, dev) = (host as usize, mem.addr());

        let (tx, rx) = mpsc::channel::<u32>();
        let (stop, busy_ns) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicU64::new(0)));
        let (st, bn) = (stop.clone(), busy_ns.clone());
        let mp = m as *const Model as usize;
        let snap = Arc::new(RoutingSnapShared::new());
        let snap_th = snap.clone();
        let lay = Mailbox::with_capacity(c.n_expert_used, c.n_embd, ntok_max);
        let layers = moe_layers.clone();
        // STRATA_TEST_WORKER_DELAY=ms: answer some requests (layer and seq picked by a hash) that much later, as a
        // worker reading experts from a cold drive would (tests the combines that give up).
        let delay = std::env::var("STRATA_TEST_WORKER_DELAY").ok().and_then(|v| v.parse::<u64>().ok()).map(Duration::from_millis);
        // The loop runs on a thread of its own pool, so the expert passes start on it at once and it takes part
        // in them instead of sleeping until a woken pool finishes (~12 us less per layer).
        // --pin: one pool thread a physical core but the first, which the thread driving the GPU takes. On Windows
        // hybrid CPUs the dedicated expert pool also prefers P-cores when the thread count fits them.
        // Wave 2: clamp the inherited pool size — serve/first-load pools can
        // exceed the bounded cap; mapped footprint is complete by now.
        let mut threads = rayon::current_num_threads()
            .min(crate::memory::bounded_cap(crate::weights::total_mapped_bytes() + crate::klsb::packed_tier_bytes()));
        let cores = worker_cores(threads, m.w.g.moe.pin, &mut threads);
        #[cfg(target_os = "linux")]
        if cores.is_some() && m.w.g.moe.pin { pin_host(); }
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads)
            .thread_name(|i| format!("strata-experts-{i}"))
            .start_handler(move |i| if let Some(c) = cores.as_ref().and_then(|c| c.get(i)) { pin_to(*c) })
            .build()?;
        let thread = std::thread::Builder::new().name("strata-cpu-experts".into()).spawn(move || pool.install(move || {
            let m = unsafe { &*(mp as *const Model) };
            let layer_hash = std::env::var("STRATA_LAYER_HASH").is_ok();
            // Missed experts not in the page cache are read from the drive: reading all of a layer's ahead keeps
            // the reads in flight together instead of one page fault at a time per compute thread.
            // Not when the model fits in RAM (the preload keeps it in the page cache): the thread's madvise calls then
            // only take CPU time from the expert threads, a core of the pinned pool (it inherits a pool thread's pin).
            let pre = (!crate::weights::fits_ram()).then(crate::weights::Prefetch::start);
            // Completion-tracked prefetch (decode audit #3): when the layer-ahead kill-switch
            // is on (`STRATA_PREFETCH_AHEAD` retained, default on), demand ranges go to the
            // tracked queue and predicted ranges for the next layer are enqueued while this
            // layer computes, so the demand path waits briefly on a ready flag instead of
            // faulting the same pages inline. `STRATA_PREFETCH_AHEAD=0` restores the legacy
            // fire-and-forget `pre.send` path exactly.
            let tracked = pre.is_some() && crate::klsb::packed::prefetch_ahead();
            // Previous token's CPU-missed expert ids per MoE layer position (the prediction
            // source when the next REQ is not up yet) and the pending prediction for the next
            // layer: (layer, was-peek-actual, token).
            let mut prev_pids: Vec<Vec<usize>> = vec![Vec::new(); moe_layers.len()];
            // Wave 4 prestage: token-before-last misses per layer (rotation at the
            // swap site); the predictor keeps only experts missed in BOTH of the
            // last two tokens at that layer.
            let mut prev2_pids: Vec<Vec<usize>> = vec![Vec::new(); moe_layers.len()];
            // Wave 5 prestage: token-before-that misses per layer (third rotation
            // swap); the predictor now keeps only experts missed in ALL THREE of
            // the last three tokens at that layer — the wave-4 two-token
            // intersection still wasted 63% of fetched bytes (4.65 GiB wasted vs
            // 2.69 GiB useful), because two-token-stable experts rotate out on
            // the third token. Three-token persistence is the strongest
            // stability signal the miss lists carry.
            let mut prev3_pids: Vec<Vec<usize>> = vec![Vec::new(); moe_layers.len()];
            // (layer, was-peek-actual, token, [(expert, enqueued bytes)]): bytes ride
            // along so consume charges useful/wasted prestage bytes. Wave 5: the
            // was-peek-actual flag is always false — peek-actual production was
            // removed (structurally unreachable, see the enqueue site), so the
            // peek counters stay 0 by construction (kept for summary compat).
            let mut pred_next: Option<(usize, bool, crate::klsb::experts::TrackedPrefetch, Vec<(usize, u64)>)> = None;

            let mut route_words = Vec::new();
            // Wave 3 (C): reused per-layer serve buffers (were one+ fresh Vec allocations per
            // layer per token). `ranges_buf` starts from the tracked-prefetch recycle pool.
            let mut keep_buf: Vec<bool> = Vec::new();
            let mut pairs_buf: Vec<(usize, usize, f32)> = Vec::new();
            let mut pair_dst_buf: Vec<(usize, usize)> = Vec::new();
            let mut kept_buf: Vec<usize> = Vec::new();
            let mut missed_buf: Vec<usize> = Vec::new();
            let mut demand_buf: Vec<usize> = Vec::new();
            let mut pred_buf: Vec<usize> = Vec::new();
            let mut peek_words: Vec<u32> = Vec::new();
            let mut ranges_buf: Vec<(usize, usize)> = crate::klsb::experts::tracked_ranges_buffer();
            let mut out_buf: Vec<f32> = Vec::new();
            let mut hidden_words = vec![0; m.cfg.n_embd];
            let mut hidden = vec![0.0; m.cfg.n_embd];
            let mut multi_hs: Vec<Vec<f32>> = Vec::with_capacity(ntok_max);
            let w = |i: usize| host as *mut u32 as usize + 4 * i;
            // Every forward raises the first MoE layer first: a newer seq there means the GPU started the next token.
            let first = moe_layers.first().map_or(0, |&il| il * lay.stride);
            while let Ok(seq) = rx.recv() {
                for (pos, &il) in moe_layers.iter().enumerate() {
                    let b = il * lay.stride;
                    let at = |o: usize| (w(b + o)) as *mut u32;
                    // Skip the layer on its skip flag, or on a newer seq on it or on the first MoE layer (the GPU
                    // already moved on to the next token, so it did not wait for this one). Waiting for the old seq
                    // would hang: a forward that failed after `begin` raised none of its layers.
                    let req = || unsafe { at(REQ).read_volatile() };
                    let skip = || unsafe {
                        let f = |o: usize| (w(first + o) as *mut u32).read_volatile();
                        skip_word(seq, at(SKIP).read_volatile(), f(REQ), f(SKIP))
                    };
                    let Some(r) = wait_req_hot(seq, req, skip, &st) else { return };
                    if r != seq { continue; }
                    // mfence: loads of write-combining memory (the Vulkan BAR mailbox) are weakly ordered, so an
                    // acquire fence (no instruction on x86) would not keep them after the REQ load.
                    fence(Ordering::SeqCst);
                    let t0 = Instant::now();
                    let rd = |o: usize| unsafe { at(o).read_volatile() };
                    let nt = (rd(NTOK) as usize).clamp(1, lay.ntok);
                    let (k, kt, n) = (lay.k, lay.k * nt, lay.n);
                    // Bulk streaming reads, as in `routing`: plain loads of the Vulkan BAR mailbox are each an
                    // uncached read (~130 us for one activation).
                    route_words.resize((3 * kt).next_multiple_of(4), 0);
                    unsafe { read_wc(at(IDS), &mut route_words) };
                    // Routing-words snapshot for the decode thread's `after_experts` (item 5):
                    // served from this RAM double buffer instead of a PCIe-mapped mailbox re-read.
                    snap_th.put(seq, il, &route_words[..3 * kt], nt);
                    let v = &route_words;
                    // Wave 3 (C): tail-keep into the reused buffer (rank-0 hot path allocates
                    // nothing); pick/drop counters exactly as `tail_select`'s.
                    {
                        let rank = TAIL_SKIP.load(Ordering::Relaxed);
                        tail_keep_into(&mut keep_buf, v, kt, k, rank);
                        if rank > 0 {
                            let cpu = (0..kt).filter(|&j| v[2 * kt + j] as i32 == -1);
                            let (picks, dropped) = cpu.fold((0, 0), |(p, d), j| (p + 1, d + u64::from(!keep_buf[j])));
                            TAIL_PICKS.fetch_add(picks, Ordering::Relaxed);
                            TAIL_DROPPED.fetch_add(dropped, Ordering::Relaxed);
                        }
                    }
                    let keep = &keep_buf;
                    // completion-tracked predictive prefetch (decode audit #3): consume the
                    // prediction enqueued during the previous layer's compute (peek-actual
                    // ranges cover this layer fully; prev-token ranges only partially).
                    // Wave 5: always false (peek-actual production removed); kept
                    // so the demand-enqueue guard below reads unchanged.
                    #[allow(unused_mut)]
                    let mut peek_covered = false;
                    // Wave 3 (B/C): experts whose ranges the consumed prediction/peek already
                    // enqueued for this layer, so the demand enqueue below does not re-issue
                    // the same page faults. `missed_ready` reuses the consume path's actual
                    // miss list instead of computing it a second time.
                    let mut pred_enq: Vec<usize> = Vec::new();
                    let mut missed_ready = false;
                    if let Some((pil, _actual, _tok, pred_experts)) = pred_next.take() {
                        if pil == il {
                            {
                                // Wave 5: the peek-actual arm is gone with its
                                // production (see enqueue site: next-layer REQ is
                                // structurally not up before this layer's DONE on
                                // the tracked path, so the class never fired —
                                // wave-4 summary peek-actual 0/0). Predictions are
                                // always prev-token class now; `_tok` (the tracked
                                // token) is dropped unwatched, as before.
                                // A prediction never blocks (item 3): no wait at all -- the demand path
                                // below faults inline exactly as before. Measure its precision against
                                // this layer's actual misses for the prestage hit-rate counters.
                                // Wave 3 (B): PREDICTED is charged at enqueue time over exactly the
                                // budget-kept experts (below); USEFUL counts kept experts that this
                                // layer actually missed on.
                                // Wave 4: per-expert bytes ride in `pred_experts`, so the same
                                // pass charges useful vs wasted enqueued bytes.
                                missed_experts_into(&mut missed_buf, v, kt, Some(keep));
                                missed_ready = true;
                                let mut useful_n = 0u64;
                                let mut useful_b = 0u64;
                                let mut wasted_b = 0u64;
                                for &(e, sz) in &pred_experts {
                                    if missed_buf.contains(&e) { useful_n += 1; useful_b += sz; } else { wasted_b += sz; }
                                }
                                PRESTAGE_USEFUL.fetch_add(useful_n, Ordering::Relaxed);
                                PRESTAGE_USEFUL_BYTES.fetch_add(useful_b, Ordering::Relaxed);
                                PRESTAGE_WASTED_BYTES.fetch_add(wasted_b, Ordering::Relaxed);
                            }
                            pred_enq = pred_experts.iter().map(|&(e, _)| e).collect();
                        } else {
                            // Prediction landed for a layer that never served (skip/race):
                            // its predicted bytes are wasted by definition — charge them
                            // and drop the ids.
                            let wasted_b: u64 = pred_experts.iter().map(|&(_, sz)| sz).sum();
                            PRESTAGE_WASTED_BYTES.fetch_add(wasted_b, Ordering::Relaxed);
                        }
                    }
                    let mut demand_token: Option<crate::klsb::experts::TrackedPrefetch> = None;
                    // Slot -1: the CPU's (-2: the GPU reads it from host memory, the host share; >= 0: in VRAM).
                    if let Some(pre) = &pre {
                        if !missed_ready {
                            missed_experts_into(&mut missed_buf, v, kt, Some(keep));
                        }
                        if !peek_covered {
                            // Demand ranges skip experts the consumed prediction already
                            // enqueued (identical ptr/len ranges would fault twice).
                            if pred_enq.is_empty() {
                                expert_ranges_into(&mut ranges_buf, m, il, &missed_buf);
                            } else {
                                demand_buf.clear();
                                demand_buf.extend(missed_buf.iter().copied().filter(|e| !pred_enq.contains(e)));
                                expert_ranges_into(&mut ranges_buf, m, il, &demand_buf);
                            }
                            let rs = std::mem::take(&mut ranges_buf);
                            ranges_buf = crate::klsb::experts::tracked_ranges_buffer();
                            // A verify of more than two tokens reads many experts: queueing all their reads before the
                            // compute threads fault on them reads a cold drive about twice as fast as racing them (the
                            // calls cost ~1 us per 128 KB when the pages are cached, too much for every decode token).
                            // Not on Windows: there each PrefetchVirtualMemory call stalls the worker even when the pages
                            // are in RAM, and MTP 2/3 decode lost 25-30% with it. Tracked mode replaces the
                            // fire-and-forget send on every platform: demand batches are never dropped and the
                            // compute path below waits (bounded) on the ready flag instead of racing the reads.
                            if tracked {
                                demand_token = Some(crate::klsb::experts::tracked_prefetch_enqueue(rs, true));
                            } else if nt > 2 && !cfg!(windows) { for (p, n) in rs { crate::weights::will_need(p, n) } } else if !rs.is_empty() { pre.send(rs) }
                        }
                        // Wave 4: routing-event clock for expert_cache's event-triggered
                        // adapt dispatch — missed uses actually served this layer.
                        SERVING_MISS_USES.fetch_add(missed_buf.len() as u64, Ordering::Relaxed);
                        if tracked {
                            // Wave 3 (C): move this layer's miss list into `prev_pids[pos]`
                            // by buffer swap (was a clone per layer per token); the swapped-out
                            // vec becomes next layer's `missed_buf` (cleared on refill).
                            // Wave 4: second rotation leaves the previous token's list in
                            // `prev2_pids[pos]` for the intersection predictor.
                            std::mem::swap(&mut missed_buf, &mut prev_pids[pos]);
                            std::mem::swap(&mut missed_buf, &mut prev2_pids[pos]);
                            // Wave 5: third rotation — prev3 takes prev2's old
                            // (t-2) list, missed_buf ends holding the t-3 list
                            // (cleared/refilled at the next layer's consume).
                            std::mem::swap(&mut missed_buf, &mut prev3_pids[pos]);
                        }
                    }
                    if !pred_enq.is_empty() {
                        pred_buf = std::mem::take(&mut pred_enq);
                    }
                    // O-CPUCACHE-002a (Pass 66): layer-ahead peek. The GPU raises each forward's MoE requests in
                    // order, so by the time this layer's experts compute, the next layer's request is usually already
                    // up. Peek it with read-only mailbox loads (the same REQ-then-fence-then-IDS order `wait_req_hot`
                    // uses) and pre-issue its tier-served misses to the async warming queue, so the next layer's
                    // matrices stage behind this layer's compute instead of stalling the loop when it reaches them.
                    // Warming only: no expert's bytes, order, or kernel changes (F-LAM-A4-4 residency rule — a hint
                    // never selects math). `STRATA_PREFETCH_AHEAD=0` disables it.
                    // Decode audit #3 / wave 5: the peek branch below WARMS tier
                    // matrices only (its former tracked peek-actual range enqueue
                    // was removed — structurally unreachable, see the branch);
                    // next-layer read-ahead ranges come from the prev-token
                    // prediction (REQ not up / wrap) so they complete behind this
                    // layer's compute instead of racing it.
                    if crate::klsb::packed::prefetch_ahead() {
                        let wrap = pos + 1 >= moe_layers.len();
                        let (nxt, npos) = if wrap { (moe_layers[0], 0) } else { (moe_layers[pos + 1], pos + 1) };
                        {
                            let nb = nxt * lay.stride;
                            let rd = |o: usize| unsafe { ((w(nb + o)) as *const u32).read_volatile() };
                            if !wrap && rd(REQ) == seq {
                                fence(Ordering::SeqCst);
                                let nnt = (rd(NTOK) as usize).clamp(1, lay.ntok);
                                let nkt = k * nnt;
                                // Wave 3 (C): reused peek/mailbox + miss buffers (were fresh
                                // allocations per layer).
                                {
                                    let cap0 = peek_words.capacity();
                                    peek_words.resize((3 * nkt).next_multiple_of(4), 0);
                                    growth_bump(cap0, peek_words.capacity());
                                }
                                unsafe { read_wc((w(nb + IDS)) as *const u32, &mut peek_words) };
                                missed_experts_into(&mut pred_buf, &peek_words, nkt, None);
                                for &e in &pred_buf {
                                    for name in ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"] {
                                        let Ok(t) = m.w.layer(nxt, name) else { continue };
                                        let mat = t.expert(e, m.cfg.n_expert);
                                        let n_elems = mat.rows * mat.cols;
                                        let ks = m.klsb_slice(&mat);
                                        if ks.as_ref().is_some_and(|ks| ks.expert_cached(n_elems)) { continue; }
                                        if ks.as_ref().is_some_and(|ks| crate::klsb::packed::tier_serves(ks.entry.entry_index, ks.elem_base)) {
                                            let ks = ks.as_ref().unwrap();
                                            crate::klsb::packed::tier_warm_enqueue(ks.entry.entry_index, ks.elem_base);
                                            crate::klsb::packed::note_ahead_enqueue();
                                        }
                                    }
                                }
                                // Wave 5: peek-actual tracked production REMOVED.
                                // Evidence it can never fire on the tracked path:
                                // this peek runs BEFORE this layer's compute/DONE,
                                // and the GPU combine for a missed layer waits on
                                // this worker's DONE before raising the next
                                // layer's REQ — so rd(REQ)==seq here is false on
                                // every served miss (the only way to reach this
                                // code; no-miss layers SKIP before it). The wave-4
                                // shipping run confirms: peek-actual 0/0 while the
                                // prev-token class measured GBs (tracked was on).
                                // The tier-warm loop above is kept (warming-only,
                                // fires on the rare racy REQ-up cases that do occur,
                                // e.g. Vulkan verdict give-ups); demand ranges for
                                // the next layer are enqueued by the prediction
                                // branch below or the next iteration's demand pass.
                            } else if tracked && pre.is_some() {
                                // REQ not up yet (or the wrap to the next token's first layer):
                                // predict from KNOWN routing history for `nxt`.
                                // Wave 5 predictor: intersection of the last THREE
                                // tokens' misses at `nxt` (prev ∩ prev2 ∩ prev3),
                                // replacing the wave-4 two-token intersection that
                                // still wasted 63% of fetched bytes (wave-3 full
                                // prev-token set: 28.4% useful). Three-token-stable
                                // experts are the temporally stable set; an empty
                                // intersection predicts nothing (demand faults inline
                                // exactly as before). When REQ IS up, the peek branch
                                // above only warms tier matrices (wave 5: peek-actual
                                // production removed as structurally unreachable) and
                                // this prediction still does not run — the next
                                // iteration's demand pass enqueues confirmed ranges.
                                // Wave 3 (B): the budget is applied per expert (never mid-expert,
                                // so a kept expert's ranges always land whole), and
                                // PREDICTED/EXPERTS count exactly the kept experts — previously
                                // both counted the full prediction while the batch was truncated
                                // by ranges, overstating the prediction denominator and hiding
                                // the useful ratio.
                                // Wave 5 also: experts whose matrices are ALL already
                                // cached/tier-served (zero read-ahead ranges) are
                                // skipped BEFORE `expert_ranges_push` — previously
                                // they were counted PREDICTED with 0 bytes and,
                                // worse, entered `pred_enq`, suppressing their
                                // demand enqueue. And `prestage_admit` bounds total
                                // waste: below 50% measured useful over >=32 MiB
                                // the predictor stands down for the run.
                                if !prev_pids[npos].is_empty() && !prev2_pids[npos].is_empty() && !prev3_pids[npos].is_empty() && prestage_admit() {
                                    ranges_buf.clear();
                                    pred_buf.clear();
                                    let mut budget_left = prestage_budget_bytes();
                                    let mut kept_bytes = 0u64;
                                    let mut pred_sizes: Vec<(usize, u64)> = Vec::new();
                                    for &e in &prev_pids[npos] {
                                        if !prev2_pids[npos].contains(&e) || !prev3_pids[npos].contains(&e) { continue; }
                                        // Wave 5 zero-range prefilter (same cached/tier
                                        // tests `expert_ranges_push` applies): skip
                                        // experts with no read-ahead ranges at all —
                                        // no push, no tier warm, no PREDICTED count,
                                        // no demand suppression via `pred_enq`.
                                        let mut any_range = false;
                                        for name in ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"] {
                                            let Ok(t) = m.w.layer(nxt, name) else { continue };
                                            let mat = t.expert(e, m.cfg.n_expert);
                                            let n_elems = mat.rows * mat.cols;
                                            let ks = m.klsb_slice(&mat);
                                            if ks.as_ref().is_some_and(|ks| ks.expert_cached(n_elems)) { continue; }
                                            if ks.as_ref().is_some_and(|ks| crate::klsb::packed::tier_serves(ks.entry.entry_index, ks.elem_base)) { continue; }
                                            any_range = true;
                                            break;
                                        }
                                        if !any_range { continue; }
                                        let start = ranges_buf.len();
                                        expert_ranges_push(&mut ranges_buf, m, nxt, std::slice::from_ref(&e));
                                        let sz: usize = ranges_buf[start..].iter().map(|&(_, l)| l).sum();
                                        if sz == 0 {
                                            ranges_buf.truncate(start);
                                            continue;
                                        }
                                        if sz > budget_left {
                                            ranges_buf.truncate(start);
                                            break;
                                        }
                                        budget_left -= sz;
                                        kept_bytes += sz as u64;
                                        pred_buf.push(e);
                                        pred_sizes.push((e, sz as u64));
                                    }
                                    if !ranges_buf.is_empty() {
                                        PRESTAGE_BYTES.fetch_add(kept_bytes, Ordering::Relaxed);
                                        PRESTAGE_EXPERTS.fetch_add(pred_buf.len() as u64, Ordering::Relaxed);
                                        PRESTAGE_PREDICTED.fetch_add(pred_buf.len() as u64, Ordering::Relaxed);
                                        let rs = std::mem::take(&mut ranges_buf);
                                        ranges_buf = crate::klsb::experts::tracked_ranges_buffer();
                                        pred_next = Some((nxt, false, crate::klsb::experts::tracked_prefetch_enqueue(rs, false), pred_sizes));
                                    }
                                }
                            }
                        }
                    }
                    // Demand path (decode audit #3): wait briefly on the tracked ready flag
                    // instead of faulting the same pages inline while the background thread is
                    // still issuing them. Bounded: on timeout (or a dropped prediction) the
                    // compute below faults inline exactly as before.
                    if let Some(tok) = &demand_token {
                        tok.wait_tracked(Duration::from_millis(20));
                    }
                    if nt > 1 {
                        // Verify batch: per-token miss rows in routed order (see the nt == 1 path below).
                        // Wave 3 (C): reused pair buffers (were fresh Vecs per layer).
                        pairs_buf.clear();
                        pair_dst_buf.clear();
                        let mut t_active = 0usize;
                        for t in 0..nt {
                            if !(t * k..(t + 1) * k).any(|j| v[2 * kt + j] as i32 == -1) { continue; }
                            unsafe { std::ptr::write_bytes(at(lay.y + t * lay.k * n) as *mut f32, 0, k * n) };
                            unsafe { std::ptr::write_bytes(at(lay.p + t * n) as *mut f32, 0, n) };
                            if multi_hs.len() <= t_active { multi_hs.push(vec![0.0; n]); }
                            unsafe { read_wc(at(lay.h + t * n), &mut hidden_words) };
                            for (dst, &word) in multi_hs[t_active].iter_mut().zip(&hidden_words) { *dst = f32::from_bits(word); }
                            let mut ord = 0usize;
                            for j in t * k..(t + 1) * k {
                                if v[2 * kt + j] as i32 == -1 {
                                    if keep[j] {
                                        pairs_buf.push((t_active, v[j] as usize, f32::from_bits(v[kt + j])));
                                        pair_dst_buf.push((t, ord));
                                    }
                                    ord += 1;
                                }
                            }
                            t_active += 1;
                        }
                        if t_active > 0 && !pairs_buf.is_empty() {
                            // Wave 3 (C): KLSB serves fill the reused `out_buf`; other paths
                            // keep the allocating `expert_rows` fallback bit-for-bit.
                            let rows_owned: Vec<f32>;
                            let rows: &[f32] = if crate::cpu_moe::expert_rows_into(m, il, &multi_hs[..t_active], &pairs_buf, &mut out_buf) {
                                &out_buf
                            } else {
                                rows_owned = crate::cpu_moe::expert_rows(m, il, &multi_hs[..t_active], &pairs_buf);
                                &rows_owned
                            };

                            for (oi, &(t, ord)) in pair_dst_buf.iter().enumerate() {
                                unsafe { std::ptr::copy_nonoverlapping(rows.as_ptr().add(oi * n), at(lay.y + t * lay.k * n + ord * n) as *mut f32, n) };
                                let w = pairs_buf[oi].2;
                                unsafe {
                                    let dst = at(lay.p + t * n) as *mut f32;
                                    let src = rows.as_ptr().add(oi * n);
                                    for i in 0..n { *dst.add(i) += w * *src.add(i); }
                                }
                            }

                        }
                    } else {
                        // Canonical combine rows: the token's miss outputs in routed order (zero rows for
                        // dropped picks), so the GPU combine sums every pick in routed order regardless of
                        // the CPU/GPU split. The partials region keeps the routed-order miss sum for the
                        // Vulkan combine.
                        if (0..k).any(|j| v[2 * kt + j] as i32 == -1) {
                            unsafe { std::ptr::write_bytes(at(lay.y) as *mut f32, 0, k * n) };
                            unsafe { std::ptr::write_bytes(at(lay.p) as *mut f32, 0, n) };
                            kept_buf.clear();
                            kept_buf.extend((0..k).filter(|&j| v[2 * kt + j] as i32 == -1 && keep[j]));
                            if !kept_buf.is_empty() {
                                unsafe { read_wc(at(lay.h), &mut hidden_words) };
                                for (h, &word) in hidden.iter_mut().zip(&hidden_words) { *h = f32::from_bits(word); }
                                pairs_buf.clear();
                                pairs_buf.extend(kept_buf.iter().map(|&j| (0, v[j] as usize, f32::from_bits(v[kt + j]))));
                                // Wave 3 (C): KLSB serves fill the reused `out_buf` (zero steady-state
                                // allocation); other paths keep the `expert_rows` fallback bits.
                                let rows_owned: Vec<f32>;
                                let rows: &[f32] = if crate::cpu_moe::expert_rows_into(m, il, std::slice::from_ref(&hidden), &pairs_buf, &mut out_buf) {
                                    &out_buf
                                } else {
                                    rows_owned = crate::cpu_moe::expert_rows(m, il, std::slice::from_ref(&hidden), &pairs_buf);
                                    &rows_owned
                                };

                                if layer_hash {
                                    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                                    for &v in &rows[..n.min(rows.len())] {
                                        let b = v.to_bits() as u64;
                                        for i in 0..8 { h = (h ^ ((b >> (8 * i)) & 0xff)).wrapping_mul(0x0000_0100_0000_01b3); }
                                    }
                                    eprintln!("LAYERHASH seq={seq} il={il} n={n} hash={h:016x}");
                                }
                                let mut mord = 0usize;
                                for j in 0..k {
                                    if v[2 * kt + j] as i32 == -1 {
                                        if let Some(oi) = kept_buf.iter().position(|&jj| jj == j) {
                                            unsafe { std::ptr::copy_nonoverlapping(rows.as_ptr().add(oi * n), at(lay.y + mord * n) as *mut f32, n) };
                                        }
                                        mord += 1;
                                    }
                                }
                                unsafe {
                                    let dst = at(lay.p) as *mut f32;
                                    for (oi, &j) in kept_buf.iter().enumerate() {
                                        let w = f32::from_bits(v[kt + j]);
                                        let src = rows.as_ptr().add(oi * n);
                                        for i in 0..n { *dst.add(i) += w * *src.add(i); }
                                    }
                                }

                            }
                        }
                    }
                    // SeqCst fences (mfence on x86) also order and flush write-combining stores (Vulkan maps the
                    // mailbox through the BAR): y before DONE, and DONE out now.
                    if let Some(d) = delay { if (seq as usize * 31 + il) % 17 == 0 { std::thread::sleep(d) } }
                    fence(Ordering::SeqCst);
                    unsafe { at(DONE).write_volatile(seq) };
                    fence(Ordering::SeqCst);
                    bn.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);

                }
            }
        }))?;
        Ok(CpuWorker { _mem: mem, host, dev, layout, seq: 0, layers, tx: Some(tx), snap, stop, busy_ns, thread: Some(thread) })
    }

    /// Start a new token: returns the sequence number the GPU must publish with.
    pub fn begin(&mut self) -> u32 {
        self.seq = self.seq.wrapping_add(1).max(1);
        let _ = self.tx.as_ref().unwrap().send(self.seq);
        self.seq
    }

    /// The sequence number of the request the GPU last raised (the value before the next `begin`).
    pub fn seq(&self) -> u32 { self.seq }

    /// Whether layer `il`'s request with sequence `seq` has been answered: its DONE word matches `seq`. A layer
    /// that skipped (no miss) never writes DONE, so callers check only layers that actually missed (Pass 66).
    pub fn answered(&self, il: usize, seq: u32) -> bool {
        let d = unsafe { (self.host as *const u32).add(il * self.layout.stride + DONE).read_volatile() };
        d == seq
    }

    /// Routing of layer `il` from the last finished request, all its tokens: (expert id, routed weight, slot or -1).
    pub fn routing(&self, il: usize) -> Vec<(i32, f32, i32)> {
        let b = il * self.layout.stride;
        let rd = |o: usize| unsafe { (self.host as *const u32).add(b + o).read_volatile() };
        let k = self.layout.k * (rd(NTOK) as usize).clamp(1, self.layout.ntok);
        // One bulk read: on Vulkan the mailbox is BAR memory, where each host read is a slow uncached access.
        let mut v = vec![0u32; (3 * k).next_multiple_of(4)];
        unsafe { read_wc((self.host as *const u32).add(b + IDS), &mut v) };
        (0..k).map(|j| (v[j] as i32, f32::from_bits(v[k + j]), v[2 * k + j] as i32)).collect()
    }

    /// Routing of layer `il` for `seq` from the worker thread's RAM double buffer (item 5), or `None`
    /// when no snapshot matches (skipped layer, rotated parity, `STRATA_ROUTE_ASYNC=0`): the caller
    /// falls back to the synchronous mailbox `routing` read, unchanged.
    pub fn routing_snap(&self, il: usize, seq: u32) -> Option<Vec<(i32, f32, i32)>> {
        if std::env::var_os("STRATA_ROUTE_ASYNC").is_some_and(|v| v == "0") { return None; }
        let (words, nt) = self.snap.get(seq, il)?;
        let kt = self.layout.k * nt;
        if words.len() < 3 * kt { return None; }
        Some((0..kt).map(|j| (words[j] as i32, f32::from_bits(words[kt + j]), words[2 * kt + j] as i32)).collect())
    }

    /// The first layer whose combine gave up waiting (verdict 2) in the last request: the layers before it ran.
    pub fn stalled_layer(&self) -> Option<usize> {
        self.layers.iter().copied().find(|&il| unsafe { (self.host as *const u32).add(il * self.layout.stride + VERDICT).read_volatile() } == 2)
    }

    /// Wait until the worker has answered layer `il` of the current request, then reopen the layer's verdict so its
    /// combine can run again.
    pub fn wait_done(&self, il: usize) -> anyhow::Result<()> {
        let at = |o: usize| unsafe { (self.host as *mut u32).add(il * self.layout.stride + o) };
        while unsafe { at(DONE).read_volatile() } != self.seq {
            anyhow::ensure!(!self.thread.as_ref().is_some_and(|t| t.is_finished()), "the CPU expert worker stopped");
            std::thread::sleep(Duration::from_micros(50));
        }
        unsafe { at(VERDICT).write_volatile(0) };
        fence(Ordering::SeqCst);
        Ok(())
    }

    /// Total time the worker spent computing experts.
    pub fn busy(&self) -> Duration { Duration::from_nanos(self.busy_ns.load(Ordering::Relaxed)) }
}

/// Wait for the GPU to raise `seq` in a layer's request word: returns the word then, or as soon as it or the skip
/// word holds a newer seq (the GPU moved on without asking); None on `stop`. Spins for 2 ms, then naps 50 us a
/// check, so a request the GPU never sends costs no core (#141).
#[cfg(target_os = "linux")]
fn n_cores() -> usize { pin_cores(1).map_or(0, |_| (0..1024).take_while(|c| std::path::Path::new(&format!("/sys/devices/system/cpu/cpu{c}")).exists()).filter(|&c| first_sibling(c) == Some(c)).count()) }

#[cfg(target_os = "linux")]
fn first_sibling(cpu: usize) -> Option<usize> {
    std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")).ok()?
        .trim().split([',', '-']).next()?.parse().ok()
}

/// One logical CPU on each physical core (the first of its SMT siblings) but the first core: `n` of them, from sysfs.
#[cfg(target_os = "linux")]
fn pin_cores(n: usize) -> Option<Vec<usize>> {
    let cores: Vec<usize> = (0..1024).take_while(|c| std::path::Path::new(&format!("/sys/devices/system/cpu/cpu{c}")).exists())
        .filter(|&c| first_sibling(c) == Some(c)).collect();
    (cores.len() > n).then(|| cores[1..=n].to_vec())
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(windows), allow(dead_code))]
struct WinCore {
    efficiency: u8,
    group: u16,
    mask: u64,
}

#[cfg_attr(not(windows), allow(dead_code))]
fn parse_core_affinity_info(buf: &[u8]) -> Vec<WinCore> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while let Some(size) = buf.get(off + 4..off + 8).map(|b| u32::from_ne_bytes(b.try_into().unwrap()) as usize) {
        if size < 8 {
            break;
        }
        let Some(end) = off.checked_add(size).filter(|&end| end <= buf.len()) else { break };
        if size >= 48 {
            let efficiency = buf[off + 9];
            let gcount = u16::from_ne_bytes([buf[off + 30], buf[off + 31]]) as usize;
            let count = if gcount == 0 { 1 } else { gcount };
            let room = ((size - 32) / 16).max(1);
            for g in 0..count.min(room) {
                let base = off + 32 + g * 16;
                if base + 16 > end {
                    break;
                }
                let mask = u64::from_ne_bytes(buf[base..base + 8].try_into().unwrap());
                let group = u16::from_ne_bytes([buf[base + 8], buf[base + 9]]);
                out.push(WinCore { efficiency, group, mask });
            }
        }
        off = end;
    }
    out
}

#[cfg_attr(not(windows), allow(dead_code))]
fn selected_performance_cpus(records: &[WinCore]) -> Option<(Vec<usize>, bool)> {
    let max_eff = records.iter().map(|r| r.efficiency).max()?;
    let hybrid = records.iter().any(|r| r.efficiency != max_eff);
    let mut cpus = Vec::new();
    for r in records.iter().filter(|r| r.efficiency == max_eff && r.group == 0 && r.mask != 0) {
        let cpu = r.mask.trailing_zeros() as usize;
        if cpu < usize::BITS as usize && !cpus.contains(&cpu) {
            cpus.push(cpu);
        }
    }
    cpus.sort_unstable();
    (!cpus.is_empty()).then_some((cpus, hybrid))
}

#[cfg_attr(not(windows), allow(dead_code))]
fn windows_affinity_plan(records: &[WinCore], threads: usize, pin: bool) -> Option<Vec<usize>> {
    if threads == 0 {
        return None;
    }
    let (mut cpus, hybrid) = selected_performance_cpus(records)?;
    if !pin && (!hybrid || threads > cpus.len()) {
        return None;
    }
    cpus.truncate(threads.min(cpus.len()));
    (!cpus.is_empty()).then_some(cpus)
}

#[cfg(windows)]
fn windows_core_records() -> Vec<WinCore> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetLogicalProcessorInformationEx(relation: u32, buf: *mut u8, len: *mut u32) -> i32;
    }
    const RELATION_PROCESSOR_CORE: u32 = 0;
    let mut len = 0u32;
    unsafe { GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, std::ptr::null_mut(), &mut len) };
    if len == 0 {
        return Vec::new();
    }
    let mut buf = vec![0u8; len as usize];
    if unsafe { GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buf.as_mut_ptr(), &mut len) } == 0 {
        return Vec::new();
    }
    buf.truncate((len as usize).min(buf.len()));
    parse_core_affinity_info(&buf)
}

#[cfg(target_os = "linux")]
fn worker_cores(threads: usize, pin: bool, out: &mut usize) -> Option<Vec<usize>> {
    if !pin {
        return None;
    }
    let cores = pin_cores(threads.min(n_cores().saturating_sub(1)).max(1));
    if let Some(c) = &cores {
        *out = c.len();
    }
    cores
}

#[cfg(windows)]
fn worker_cores(threads: usize, pin: bool, _out: &mut usize) -> Option<Vec<usize>> {
    let records = windows_core_records();
    windows_affinity_plan(&records, threads, pin)
}

#[cfg(not(any(target_os = "linux", windows)))]
fn worker_cores(_threads: usize, _pin: bool, _out: &mut usize) -> Option<Vec<usize>> { None }

fn set_affinity(cpus: &[usize]) {
    #[cfg(target_os = "linux")]
    unsafe {
        unsafe extern "C" { fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32; }
        let mut set = [0u64; 16];
        for &c in cpus { if c < 1024 { set[c / 64] |= 1 << (c % 64); } }
        sched_setaffinity(0, 128, set.as_ptr());
    }
    #[cfg(windows)]
    unsafe {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentThread() -> *mut core::ffi::c_void;
            fn SetThreadAffinityMask(thread: *mut core::ffi::c_void, mask: usize) -> usize;
            fn SetThreadPriority(thread: *mut core::ffi::c_void, priority: i32) -> i32;
        }
        let mut mask = 0usize;
        for &c in cpus {
            if c < usize::BITS as usize {
                mask |= 1usize << c;
            }
        }
        if mask != 0 {
            let thread = GetCurrentThread();
            if SetThreadAffinityMask(thread, mask) != 0 {
                SetThreadPriority(thread, 1);
            }
        }
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    let _ = cpus;
}

fn pin_to(cpu: usize) { set_affinity(&[cpu]); }

/// The calling thread (it drives the GPU and spins in CUDA's waits) to the first physical core and its siblings.
#[cfg(target_os = "linux")]
fn pin_host() {
    let sib = std::fs::read_to_string("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list").unwrap_or_default();
    let cpus: Vec<usize> = sib.trim().split(',').filter_map(|x| x.split('-').next()?.parse().ok()).collect();
    if !cpus.is_empty() { set_affinity(&cpus); }
}

/// The skip word a layer's wait reads for `seq`: a newer seq the GPU raised on the first MoE layer (`first_req`,
/// `first_skip`), else the layer's own (`own`).
fn skip_word(seq: u32, own: u32, first_req: u32, first_skip: u32) -> u32 {
    let newer = |v: u32| v != 0 && (v.wrapping_sub(seq) as i32) > 0;
    if newer(first_req) { first_req } else if newer(first_skip) { first_skip } else { own }
}

fn wait_req(seq: u32, req: impl Fn() -> u32, skip: impl Fn() -> u32, stop: &AtomicBool) -> Option<u32> {
    let ahead = |v: u32| v != 0 && (v.wrapping_sub(seq) as i32) >= 0;
    let t0 = Instant::now();
    loop {
        let r = req();
        if r == seq || ahead(r) || ahead(skip()) { return Some(r); }
        if stop.load(Ordering::Relaxed) { return None; }
        if t0.elapsed() < Duration::from_millis(2) { std::hint::spin_loop(); } else { std::thread::sleep(Duration::from_micros(50)); }
    }
}

/// `wait_req` on one thread of the current pool while the others spin until it returns (2 ms at most each), so the
/// expert passes that follow start on awake threads instead of waking a sleeping pool on the critical path. On the
/// Qwen3.8-Flash-Next Gyro file (RTX 3060, 6 threads) worker time went from ~10.4 to ~9.1 ms a token. A request
/// already there skips the broadcast: the threads are still awake from the last layer.
fn wait_req_hot(seq: u32, req: impl Fn() -> u32 + Sync, skip: impl Fn() -> u32 + Sync, stop: &AtomicBool) -> Option<u32> {
    let ahead = |v: u32| v != 0 && (v.wrapping_sub(seq) as i32) >= 0;
    let r = req();
    if r == seq || ahead(r) || ahead(skip()) || rayon::current_num_threads() < 2 { return wait_req(seq, req, skip, stop); }
    let (done, out) = (AtomicBool::new(false), std::sync::Mutex::new(None));
    rayon::broadcast(|ctx| {
        if ctx.index() == 0 {
            *out.lock().unwrap() = wait_req(seq, &req, &skip, stop);
            done.store(true, Ordering::Release);
        } else {
            let t0 = Instant::now();
            while !done.load(Ordering::Acquire) && t0.elapsed() < Duration::from_millis(2) { std::hint::spin_loop(); }
        }
    });
    out.into_inner().unwrap()
}

/// Copies `out.len()` (a multiple of 4) words from 16-byte aligned `p`. On write-combining memory (the Vulkan BAR
/// mailbox) streaming loads fetch a whole 64-byte line per read instead of one uncached read per load.
pub(crate) unsafe fn read_wc(p: *const u32, out: &mut [u32]) {
    #[cfg(target_feature = "sse4.1")]
    for (i, c) in out.chunks_exact_mut(4).enumerate() {
        use std::arch::x86_64::*;
        unsafe { _mm_storeu_si128(c.as_mut_ptr() as *mut __m128i, _mm_stream_load_si128(p.add(4 * i) as *const __m128i)) };
    }
    #[cfg(not(target_feature = "sse4.1"))]
    unsafe { std::ptr::copy_nonoverlapping(p, out.as_mut_ptr(), out.len()) };
}

impl Drop for CpuWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.tx = None;
        if let Some(t) = self.thread.take() { let _ = t.join(); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, AtomicUsize};

    /// A request that never comes (#141): after 2 ms of spinning the wait naps, so it checks the word a few
    /// thousand times a second instead of millions.
    #[test]
    fn a_wait_for_a_request_that_never_comes_naps() {
        let (stop, checks) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(0)));
        let (st, ch) = (stop.clone(), checks.clone());
        let t = std::thread::spawn(move || wait_req(5, || { ch.fetch_add(1, Ordering::Relaxed); 4 }, || 0, &st));
        std::thread::sleep(Duration::from_millis(30));
        let a = checks.load(Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(100));
        let b = checks.load(Ordering::Relaxed);
        stop.store(true, Ordering::Relaxed);
        assert_eq!(t.join().unwrap(), None, "stop ends the wait");
        assert!(b - a < 10_000, "{} checks in 100 ms: still spinning", b - a);
    }

    /// The hot wait sees a request that comes while the pool spins, one that comes after the spin, and a skip.
    #[test]
    fn a_hot_wait_sees_its_request() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let stop = AtomicBool::new(false);
        pool.install(|| {
            assert_eq!(wait_req_hot(5, || 5, || 0, &stop), Some(5));
            assert_eq!(wait_req_hot(5, || 4, || 5, &stop), Some(4), "the layer was skipped");
            for ms in [1, 10] {
                let req = AtomicU32::new(4);
                std::thread::scope(|s| {
                    s.spawn(|| { std::thread::sleep(Duration::from_millis(ms)); req.store(5, Ordering::Relaxed); });
                    assert_eq!(wait_req_hot(5, || req.load(Ordering::Relaxed), || 0, &stop), Some(5), "request after {ms} ms");
                });
            }
        });
    }

    #[test]
    fn a_wait_ends_on_its_seq_or_a_newer_one() {
        let stop = AtomicBool::new(false);
        assert_eq!(wait_req(5, || 5, || 0, &stop), Some(5));
        assert_eq!(wait_req(5, || 6, || 0, &stop), Some(6), "the GPU moved on");
        assert_eq!(wait_req(5, || 4, || 5, &stop), Some(4), "the layer was skipped");
        let req = AtomicU32::new(4);
        std::thread::scope(|s| {
            s.spawn(|| { std::thread::sleep(Duration::from_millis(10)); req.store(5, Ordering::Relaxed); });
            assert_eq!(wait_req(5, || req.load(Ordering::Relaxed), || 0, &stop), Some(5), "a request after the spin is still seen");
        });
    }

    /// A forward that failed after `begin` raised none of its layers: the next token's seq on the first MoE layer
    /// ends the wait for the old one, so the worker gets to the layer the GPU waits on.
    #[test]
    fn a_newer_seq_on_the_first_layer_ends_the_old_token() {
        let stop = AtomicBool::new(false);
        assert_eq!(skip_word(7, 3, 8, 0), 8);
        assert_eq!(skip_word(7, 3, 0, 8), 8);
        assert_eq!(skip_word(7, 3, 7, 0), 3, "seq 7 on the first layer is this token's own");
        assert_eq!(skip_word(7, 3, 0, 7), 3);
        assert_eq!(skip_word(u32::MAX, 0, 1, 0), 1, "seq 1 follows u32::MAX");
        assert_eq!(wait_req(7, || 6, || skip_word(7, 0, 8, 0), &stop), Some(6), "the layer is left");
    }

    /// Mailbox words for a request's (expert, weight, slot) picks.
    fn words(picks: &[(u32, f32, i32)]) -> Vec<u32> {
        let kt = picks.len();
        let mut v = vec![0u32; 3 * kt];
        for (j, &(e, w, s)) in picks.iter().enumerate() { (v[j], v[kt + j], v[2 * kt + j]) = (e, w.to_bits(), s as u32); }
        v
    }

    #[test]
    fn tail_keep_drops_low_ranked_cpu_picks_only() {
        // One token of 4 picks, out of weight order: ranks 2, 0, 3, 1; expert 11 is in VRAM.
        let v = words(&[(10, 0.2, -1), (11, 0.4, 3), (12, 0.1, -1), (13, 0.3, -1)]);
        assert_eq!(tail_keep(&v, 4, 4, 0), [true; 4]);
        assert_eq!(tail_keep(&v, 4, 4, 2), [false, true, false, true]);
        assert_eq!(tail_keep(&v, 4, 4, 1), [false, true, false, false]);
        assert_eq!(tail_keep(&v, 4, 4, 4), [true; 4]);
    }

    #[test]
    fn tail_keep_runs_an_expert_any_token_of_a_window_ranks_high() {
        // Expert 7 is rank 2 in token 0 and rank 0 in token 1; expert 8 is rank 2 in token 1 only.
        let v = words(&[(5, 0.5, 0), (6, 0.3, -1), (7, 0.2, -1), (7, 0.6, -1), (9, 0.3, 2), (8, 0.1, -1)]);
        assert_eq!(tail_keep(&v, 6, 3, 2), [true, true, true, true, true, false]);
    }

    #[test]
    fn tail_keep_breaks_weight_ties_by_position() {
        let v = words(&[(1, 0.25, -1), (2, 0.25, -1), (3, 0.25, -1), (4, 0.25, -1)]);
        assert_eq!(tail_keep(&v, 4, 4, 2), [true, true, false, false]);
    }

    fn core_rec(efficiency: u8, group: u16, mask: u64) -> Vec<u8> {
        let mut r = vec![0u8; 48];
        r[4..8].copy_from_slice(&48u32.to_ne_bytes());
        r[9] = efficiency;
        r[30..32].copy_from_slice(&1u16.to_ne_bytes());
        r[32..40].copy_from_slice(&mask.to_ne_bytes());
        r[40..42].copy_from_slice(&group.to_ne_bytes());
        r
    }

    #[test]
    fn windows_hybrid_topology_parses_p_cores_and_respects_threads() {
        let mut buf = Vec::new();
        for cpu in 0..8u64 {
            buf.extend(core_rec(1, 0, (1u64 << cpu) | (1u64 << (cpu + 16))));
        }
        for cpu in 8..12u64 {
            buf.extend(core_rec(0, 0, 1u64 << cpu));
        }
        let records = parse_core_affinity_info(&buf);
        assert_eq!(records.len(), 12);
        let (cpus, hybrid) = selected_performance_cpus(&records).unwrap();
        assert!(hybrid);
        assert_eq!(cpus, (0..8).collect::<Vec<_>>());
        assert_eq!(windows_affinity_plan(&records, 8, false), Some((0..8).collect()));
        assert_eq!(windows_affinity_plan(&records, 4, false), Some(vec![0, 1, 2, 3]));
        assert_eq!(windows_affinity_plan(&records, 12, false), None, "--threads over P-cores stays unpinned");
        assert_eq!(windows_affinity_plan(&records, 12, true), Some((0..8).collect()));
        let truncated = &buf[..buf.len() - 5];
        assert_eq!(parse_core_affinity_info(truncated).len(), 11);
    }

    #[test]
    fn windows_non_hybrid_affinity_is_opt_in_and_keeps_physical_cores() {
        let mut buf = Vec::new();
        for cpu in [0u64, 2, 4, 6, 8, 10] {
            buf.extend(core_rec(0, 0, (1u64 << cpu) | (1u64 << (cpu + 1))));
        }
        let records = parse_core_affinity_info(&buf);
        let (cpus, hybrid) = selected_performance_cpus(&records).unwrap();
        assert!(!hybrid);
        assert_eq!(cpus, vec![0, 2, 4, 6, 8, 10]);
        assert_eq!(windows_affinity_plan(&records, 6, false), None);
        assert_eq!(windows_affinity_plan(&records, 6, true), Some(cpus.clone()));
        assert_eq!(windows_affinity_plan(&records, 4, true), Some(vec![0, 2, 4, 6]));
        assert_eq!(windows_affinity_plan(&[], 4, true), None);
    }

    #[test]
    fn a_token_whose_cpu_picks_were_all_dropped_is_still_answered() {
        // Token 0: its one CPU pick is dropped; token 1: GPU picks only; token 2: its CPU pick runs.
        let v = words(&[(1, 0.9, 0), (2, 0.1, -1), (3, 0.6, 1), (4, 0.4, 2), (5, 0.7, -1), (6, 0.3, 4)]);
        let keep = tail_keep(&v, 6, 2, 1);
        assert_eq!(cpu_picks(&v, 6, 2, 0, &keep), (vec![], true));
        assert_eq!(cpu_picks(&v, 6, 2, 1, &keep), (vec![], false));
        assert_eq!(cpu_picks(&v, 6, 2, 2, &keep), (vec![(5, 0.7)], true));
    }
}

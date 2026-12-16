# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""SoloSpec online trainer, main recipe (example: configs/qwen3_8b.yaml).

SoloSpec turns a frozen LLM into its own drafter. A LoRA "draft mode" proposes a whole block of 32 tokens in one
forward pass; the same model without the LoRA verifies the block in one more pass and keeps the longest prefix that
matches its own greedy decoding (two passes per block). This trainer runs that decoding loop online on training
prompts and trains the LoRA to maximize the expected number of accepted tokens per block.

Read top-down:
  1. Config         every knob, from a YAML file plus key=value overrides
  2. Model + LoRA   frozen BF16 model, trainable fp32 LoRA on the family's target modules
  3. Slots          persistent decoding slots; a finished slot is refilled with a new prompt
  4. Draft pass     LoRA on, bidirectional within the block, inputs = the carry or mask tokens
  5. Verify pass    LoRA off, causal: the verifier's greedy tokens decide what is accepted
  6. Acceptance     accepted prefix, pending bonus, and the EOS and budget boundary for supervision
  7. Carry          the verifier's top-k distributions become the next block's draft inputs
  8. Training step  draft -> verify -> loss (loss.py) -> backward -> commit
  9. Main loop      optimizer (AdamW, cosine LR), logging, checkpoints, resume; 1 GPU or torchrun data parallel

Run:  python -m solospec_train.train configs/qwen3_8b.yaml [key=value ...]
      torchrun --nproc_per_node 2 -m solospec_train.train configs/qwen3_8b.yaml [key=value ...]
      python -m solospec_train.train configs/qwen3_8b.yaml resume=runs/qwen3_8b/step_1500    (continue a run)
"""
import fcntl
import json
import math
import os
import pickle
import shutil
import sys
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

from .data import PromptStream
from .families import family_for
from .loss import ce_loss, el_loss


# ----------------------------------------------------------------------------------------------------------------
# 1. Config
# ----------------------------------------------------------------------------------------------------------------

@dataclass
class Config:
    model: str                 # Hugging Face name or local path of the frozen model
    data: list                 # prompt sources: [{path, weight}]; see data.py for the path forms
    output_dir: str            # adapters (step_N/) and metrics.jsonl go here
    lora_rank: int             # LoRA rank and alpha (a warm start keeps the adapter's own)
    lora_alpha: int
    block_len: int             # tokens per draft block
    carry_topk: int            # verifier tokens kept per position in the carry
    slots_per_gpu: int         # blocks one GPU drafts per forward pass (one per slot)
    blocks_per_step: int       # blocks per optimizer step over all GPUs; > slots x GPUs accumulates gradients
    total_steps: int           # optimizer steps; the cosine LR schedule reaches 0 here
    lr: float
    weight_decay: float
    max_grad_norm: float
    el_weight: float           # weight of the expected-acceptance-length loss
    ce_weight: float           # weight of the cross-entropy loss
    ce_position_decay: float   # CE weight of block position j is exp(-decay * j)
    max_prompt_len: int        # longer prompts are skipped
    max_new_tokens: int        # a slot is refilled after this many generated tokens (or at EOS)
    think_prob: float          # share of prompts rendered with thinking on
    seed: int
    log_every: int
    save_every: int
    dist_backend: str          # torchrun only: nccl, or gloo where NCCL is unavailable (slower gradient all-reduce)
    init_adapter: str = None   # warm start: a saved adapter directory
    start_step: int = 0        # warm start: the step the LR schedule continues from
    run_steps: int = None      # stop after this many steps (default: at total_steps); the LR schedule is unchanged
    resume: str = None         # continue an interrupted run from a checkpoint step_N/ (adapter + optimizer state)


def load_config(path, overrides):
    values = yaml.safe_load(open(path))
    for item in overrides:                       # key=value; the value is parsed as YAML (numbers, null, lists)
        key, _, value = item.partition('=')
        values[key] = yaml.safe_load(value)
    return Config(**values)


# ----------------------------------------------------------------------------------------------------------------
# 2. Model + LoRA
# ----------------------------------------------------------------------------------------------------------------

def grouped_sdpa(module, query, key, value, attention_mask, scaling=None, **kwargs):
    """Attention for models with several query heads per KV head, without copying K/V for every query head.

    With an explicit mask, transformers' SDPA path repeats K and V up to the number of query heads. In the draft pass
    autograd then keeps those copies of the whole prefix in every layer until the backward: about 39 GB for Qwen3-8B
    with 16 slots at 4K tokens. Here the query heads that share a KV head are stacked along the query axis instead:
    the same attention, no copies."""
    n_rep = query.shape[1] // key.shape[1]
    if attention_mask is None or n_rep == 1:
        return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, **kwargs)
    batch, heads, q_len, dim = query.shape
    query = query.reshape(batch, key.shape[1], n_rep * q_len, dim)     # query head h reads KV head h // n_rep
    out = F.scaled_dot_product_attention(query, key, value, attn_mask=attention_mask.repeat(1, 1, n_rep, 1),
                                         scale=scaling)
    return out.reshape(batch, heads, q_len, dim).transpose(1, 2).contiguous(), None


AttentionInterface.register('grouped_sdpa', grouped_sdpa)
AttentionMaskInterface.register('grouped_sdpa', sdpa_mask)          # masks are built as for 'sdpa'


def load_model(cfg, device):
    """The frozen model in BF16 with one LoRA adapter. The adapter is on in the draft pass and off in the verify
    pass, so a single copy of the weights serves as both drafter and verifier."""
    tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    model = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=torch.bfloat16, attn_implementation='grouped_sdpa',
                                                 device_map={'': device})
    family = family_for(model.config, tokenizer)
    torch.manual_seed(cfg.seed)                  # the same LoRA initialization on every GPU
    adapter = cfg.resume or cfg.init_adapter
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=cfg.lora_rank, lora_alpha=cfg.lora_alpha, lora_dropout=0.0,
                                                 target_modules=family.lora_target_modules, task_type='CAUSAL_LM'))
    lora_params = [p for p in model.parameters() if p.requires_grad]
    for p in lora_params:
        p.data = p.data.float()                  # LoRA weights, gradients and Adam state in fp32
    return tokenizer, model, family, lora_params


# ----------------------------------------------------------------------------------------------------------------
# 3. Slots
# ----------------------------------------------------------------------------------------------------------------

class Slots:
    """The decoding slots of one GPU. Each slot continues one prompt with the frozen model's greedy decoding, one
    block per step, until EOS or max_new_tokens; then it is refilled with a new prompt.

    Per slot, the next block's draft inputs are kept as top-k token ids and probabilities: row 0 is one-hot on the
    pending token (the last decoded token, not yet in the cache), other rows are the carry or one-hot mask tokens.
    """

    def __init__(self, n, cfg, family, device):
        self.cache = family.make_cache(n, device)
        self.generated = [0] * n
        self.finished = [True] * n
        self.input_ids = torch.full((n, cfg.block_len, cfg.carry_topk), family.mask_id, device=device)
        self.input_probs = torch.zeros(n, cfg.block_len, cfg.carry_topk, device=device)
        self.input_probs[..., 0] = 1.0

    @torch.no_grad()
    def refill(self, model, family, stream, eos_id):
        """Start a new prompt in every finished slot. The frozen model (LoRA off) prefills the prompts in one batch;
        its greedy next token becomes the slot's pending token. Returns the number of new prompts."""
        empty = [s for s, done in enumerate(self.finished) if done]
        if not empty:
            return 0
        prompts = [stream.next() for _ in empty]
        lengths = torch.tensor([len(p) for p in prompts], device=self.input_ids.device)
        ids = torch.full((len(prompts), int(lengths.max())), eos_id, device=lengths.device)
        for i, prompt in enumerate(prompts):     # right padding, masked out
            ids[i, :len(prompt)] = torch.tensor(prompt, device=lengths.device)
        padding_mask = torch.arange(ids.shape[1], device=ids.device) < lengths.unsqueeze(1)
        prompt_kv = DynamicCache()
        with model.disable_adapter():
            # logits only at the prompts' last positions: [prompt, last position of each prompt, vocab]
            logits = model(input_ids=ids, attention_mask=padding_mask.long(), past_key_values=prompt_kv,
                           use_cache=True, logits_to_keep=lengths - 1).logits
        first_tokens = logits.diagonal(dim1=0, dim2=1).argmax(0)
        for i, s in enumerate(empty):
            self.cache.insert(s, prompt_kv, i, len(prompts[i]))
            self.generated[s], self.finished[s] = 0, False
            self.input_ids[s] = family.mask_id
            self.input_probs[s] = 0.0
            self.input_probs[s, :, 0] = 1.0
            self.input_ids[s, 0, 0] = first_tokens[i]
        return len(empty)


# ----------------------------------------------------------------------------------------------------------------
# 4. Draft pass
# ----------------------------------------------------------------------------------------------------------------

def draft_pass(model, family, slots, block_len):
    """Paper: the draft pass. With the LoRA on, the model reads each slot's block in one forward pass. Position j's
    input is the expected embedding sum_k p_k E[id_k] of its draft input (one-hot: the pending token at j = 0, else
    a mask token; soft where a carry exists). Every position sees the slot's committed prefix and the whole block
    (bidirectional). Row j of the logits proposes the token at block position j."""
    embed = model.get_input_embeddings()
    with torch.no_grad():
        inputs = (embed(slots.input_ids) * slots.input_probs.unsqueeze(-1).to(embed.weight.dtype)).sum(-2)
    mask = family.draft_attention_mask(slots.cache, block_len)
    positions = slots.cache.positions(block_len)
    with family.draft_state(slots.cache), family.draft_routing(model):
        logits = model(inputs_embeds=inputs, attention_mask=mask, position_ids=positions,
                       past_key_values=slots.cache.kv, use_cache=True).logits
    logits[:, :, family.mask_id] = -1e4          # the draft never proposes the mask token
    return logits


def propose(draft_logits, pending):
    """The draft's proposal: its greedy token at every block position, with the pending token at position 0."""
    proposal = draft_logits.detach().argmax(-1)
    proposal[:, 0] = pending
    return proposal


# ----------------------------------------------------------------------------------------------------------------
# 5. Verify pass
# ----------------------------------------------------------------------------------------------------------------

@torch.no_grad()
def verify_pass(model, family, slots, proposal):
    """Paper: the verify pass. The frozen model (LoRA off) reads the proposed block causally, as if decoding those
    tokens one by one. Row j of its logits is the target for block position j + 1. The block's KV rows stay in the
    cache until the training step commits the rows within the EOS and token-budget boundary."""
    block_len = proposal.shape[1]
    visible = torch.cat([slots.cache.valid, slots.cache.valid.new_ones(len(proposal), block_len)], dim=1)
    positions = slots.cache.positions(block_len)
    with model.disable_adapter(), family.verify_state(slots.cache):
        return model(input_ids=proposal, attention_mask=visible.long(), position_ids=positions,
                     past_key_values=slots.cache.kv, use_cache=True).logits


# ----------------------------------------------------------------------------------------------------------------
# 6. Acceptance
# ----------------------------------------------------------------------------------------------------------------

def accept(proposal, verify_logits):
    """Greedy acceptance (the verifier decodes at temperature 0). Draft token j is accepted if it equals the
    verifier's greedy token at row j - 1 and every earlier draft token was accepted. The verifier's token right after
    the accepted prefix, the bonus token, is always correct: it becomes the next pending token."""
    greedy = verify_logits.argmax(-1)            # greedy[:, j] is the verifier's token for position j + 1
    n_accept = (proposal[:, 1:] == greedy[:, :-1]).int().cumprod(1).sum(1)
    bonus = greedy.gather(1, n_accept.unsqueeze(1)).squeeze(1)
    return greedy, n_accept, bonus


def block_boundaries(proposal, n_accept, bonus, remaining, eos_id):
    """Return committed content rows, supervised draft positions and terminal slots for this block.

    The pending token is position 0. A draft decision that predicts EOS is supervised if it is within the
    request budget, but EOS itself is never a content token. A bonus after a rejection is pending for the
    next block unless it is EOS. Its draft position is supervised only if that position was reachable.
    """
    width = proposal.shape[1]
    positions = torch.arange(width, device=proposal.device)
    first_eos = torch.where(proposal == eos_id, positions, width).amin(dim=1)
    verified = 1 + n_accept
    kept = torch.minimum(torch.minimum(verified, first_eos), remaining)
    active = (positions > 0) & (positions <= kept[:, None]) & (positions < remaining[:, None])
    finished = (kept < verified) | (kept == remaining) | (bonus == eos_id)
    return kept, active, finished


# ----------------------------------------------------------------------------------------------------------------
# 7. Carry
# ----------------------------------------------------------------------------------------------------------------

@torch.no_grad()
def carry(verify_logits, n_committed, bonus, topk, mask_id):
    """Paper: the carry. When c tokens of a block are committed, its positions c + 1 .. L - 1 become positions
    1 .. L - 1 - c of the next block. Instead of a mask token, each gets the verifier's distribution for that
    position (top-k, mask token removed, renormalized) as a soft draft input. Row 0 is the bonus token; positions
    past the old block stay mask tokens. Returns the next block's (ids, probs)."""
    n_slots, block_len, _ = verify_logits.shape
    probs = torch.softmax(verify_logits.float(), dim=-1)
    top_probs, top_ids = probs.topk(topk, dim=-1)
    top_probs = top_probs * (top_ids != mask_id)
    top_probs = top_probs / top_probs.sum(-1, keepdim=True).clamp_min(1e-9)

    m = torch.arange(block_len, device=verify_logits.device)
    row = n_committed.unsqueeze(1) + m - 1       # next position m = old position c + m = verifier row c + m - 1
    carried = (m >= 1) & (row <= block_len - 2)  # ... which must lie inside the old block
    row = row.clamp(0, block_len - 1).unsqueeze(-1).expand(-1, -1, topk)
    ids = torch.where(carried.unsqueeze(-1), top_ids.gather(1, row), mask_id)
    p = torch.where(carried.unsqueeze(-1), top_probs.gather(1, row), 0.0)
    p[..., 0] = torch.where(carried, p[..., 0], 1.0)
    ids[:, 0] = bonus.unsqueeze(1)
    p[:, 0] = 0.0
    p[:, 0, 0] = 1.0
    return ids, p


# ----------------------------------------------------------------------------------------------------------------
# 8. Training step
# ----------------------------------------------------------------------------------------------------------------

def training_step(model, family, slots, cfg, eos_id, loss_scale):
    """One block for every slot: draft, verify, accept, loss + backward, commit. Returns the step statistics."""
    block_len = cfg.block_len
    draft_logits = draft_pass(model, family, slots, block_len)
    proposal = propose(draft_logits, slots.input_ids[:, 0, 0])
    verify_logits = verify_pass(model, family, slots, proposal)
    greedy, n_accept, bonus = accept(proposal, verify_logits)

    # Loss on the active set. Draft row j and verifier row j - 1 both describe block position j.
    remaining = (cfg.max_new_tokens - n_accept.new_tensor(slots.generated)).clamp_min(0)
    kept, active, finished = block_boundaries(proposal, n_accept, bonus, remaining, eos_id)
    teacher = torch.cat([verify_logits[:, :1], verify_logits[:, :-1]], dim=1)
    targets = torch.cat([greedy[:, :1], greedy[:, :-1]], dim=1)
    el = el_loss(draft_logits, teacher, active)
    ce = ce_loss(draft_logits, targets, active, cfg.ce_position_decay)
    (loss_scale * (cfg.el_weight * el + cfg.ce_weight * ce)).backward()

    counts = kept.tolist()
    with torch.no_grad():
        family.commit(slots.cache, kept)
    slots.generated = [generated + count for generated, count in zip(slots.generated, counts)]
    slots.finished = finished.tolist()
    slots.input_ids, slots.input_probs = carry(verify_logits, kept, bonus, cfg.carry_topk, family.mask_id)
    tokens = sum(counts)
    return {'el': el.item(), 'ce': ce.item(), 'blocks': len(counts),
            'accept_len': tokens, 'tokens': tokens}


# ----------------------------------------------------------------------------------------------------------------
# 9. Main loop
# ----------------------------------------------------------------------------------------------------------------

def optimizer_step(optimizer, params, cfg, step, world):
    """Average the LoRA gradients over GPUs, clip, set the cosine learning rate (no warmup), AdamW update."""
    if world > 1:                                # one collective for all LoRA gradients
        grads = [p.grad for p in params]
        flat = torch.cat([g.flatten() for g in grads])
        dist.all_reduce(flat)
        flat /= world
        for g, chunk in zip(grads, flat.split([g.numel() for g in grads])):
            g.copy_(chunk.view_as(g))
    grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
    lr = cfg.lr * 0.5 * (1.0 + math.cos(math.pi * step / cfg.total_steps))
    if torch.isfinite(grad_norm):                # a non-finite gradient skips the update
        for group in optimizer.param_groups:
            group['lr'] = lr
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return lr, float(grad_norm)


def checkpoints(output_dir):
    return {int(path.name[5:]): path for path in Path(output_dir).glob('step_*')
            if path.name[5:].isascii() and path.name[5:].isdigit() and path.is_dir() and not path.is_symlink()}


def interrupted_checkpoint_fallback(existing):
    """Find the last readable trainer state when an interrupted legacy save left two checkpoint directories."""
    newest = max(existing)
    state_files = [(step, existing[step] / 'trainer_state.pt') for step in sorted(existing, reverse=True)]
    if not any(path.is_file() for step, path in state_files if step < newest):
        return None           # a completed save retires every older optimizer state
    for step, path in state_files:
        if not path.is_file():
            continue
        try:
            # Check the archive and state metadata without copying large Adam tensors into host memory.
            state = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
        except (OSError, EOFError, RuntimeError, ValueError, pickle.UnpicklingError):
            continue
        if not isinstance(state, dict) or type(state.get('step')) is not int or state['step'] != step:
            continue
        optimizer = state.get('optimizer')
        if isinstance(optimizer, dict) and {'state', 'param_groups'} <= optimizer.keys():
            return existing[step] if step < newest else None
    return None


def restore_metrics(output_dir, step):
    """Keep the latest attempt through the restored step and archive every displaced or normalized record."""
    path = Path(output_dir) / 'metrics.jsonl'
    if not path.exists():
        return
    with path.open('rb') as metrics:
        retained = []
        normalized = {}
        has_nonfinite = False

        # The public trainer wrote NaN and Infinity when a gradient or loss was non-finite.
        def replace_nonfinite(_):
            nonlocal has_nonfinite
            has_nonfinite = True
            return None

        offset = 0
        for line in iter(metrics.readline, b''):
            has_nonfinite = False
            try:
                record = json.loads(line, parse_constant=replace_nonfinite)
                record_step = record['step']
                if type(record_step) is not int:
                    raise ValueError('Expected an integer step')
            except (ValueError, TypeError, KeyError) as exc:
                if line.endswith(b'\n'):
                    raise ValueError(f'Invalid metrics record in {path}. Resume with a separate output_dir.') from exc
                # A process can stop partway through its final record.
                break

            if record_step <= step:
                # Older trainers appended to the log after a restart, so a
                # later attempt can supersede several already logged steps.
                while retained and retained[-1][0] >= record_step:
                    retained.pop()
                if has_nonfinite:
                    normalized[offset] = (json.dumps(record, allow_nan=False) + '\n').encode()
                retained.append((record_step, offset, len(line), has_nonfinite or line.endswith(b'\n')))
            offset += len(line)

        size = metrics.seek(0, os.SEEK_END)
        removed = size - sum(length for _, _, length, _ in retained)
        needs_newline = bool(retained and not retained[-1][3])
        if not removed and not needs_newline and not normalized:
            return
        if path.is_symlink():
            raise ValueError(f'Cannot rewind shared metrics at {path}. Resume with a separate output_dir.')

        with TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp) / 'metrics.jsonl'
            metrics.seek(0)
            with staged.open('wb') as clean, NamedTemporaryFile(
                    dir=path.parent, prefix='metrics-rolled-back-', suffix='.log', delete=False) as archive:
                try:
                    for _, start, length, _ in retained:
                        while metrics.tell() < start:
                            superseded = metrics.readline()
                            if not superseded:
                                raise OSError(f'{path} changed while restoring metrics')
                            archive.write(superseded)
                        line = metrics.read(length)
                        if len(line) != length:
                            raise OSError(f'{path} changed while restoring metrics')
                        if start in normalized:
                            archive.write(line)
                            line = normalized[start]
                        clean.write(line)
                    shutil.copyfileobj(metrics, archive)
                    if needs_newline:
                        clean.write(b'\n')
                    for handle in (clean, archive):
                        handle.flush()
                        os.fsync(handle.fileno())
                    shutil.copymode(path, staged)
                    os.replace(staged, path)
                except OSError:
                    Path(archive.name).unlink()
                    raise
            if removed or normalized:
                print(f'[solospec] preserved original metrics in {archive.name}', file=sys.stderr)
            else:
                Path(archive.name).unlink()


@contextmanager
def training_output(cfg, rank, world):
    """Keep independent runs from appending to the same metrics and pruning each other's optimizer state."""
    with ExitStack() as resources:
        error = [None]
        if rank == 0:
            root = Path(cfg.output_dir).resolve()
            try:
                root.mkdir(parents=True, exist_ok=True)
                lock = resources.enter_context((root / '.training.lock').open('a'))
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise ValueError(f'Another trainer is writing to {root}. Choose a separate output_dir.')
                existing = checkpoints(root)
                if existing or (root / 'metrics.jsonl').exists():
                    if existing and cfg.resume:
                        fallback = interrupted_checkpoint_fallback(existing)
                        if fallback is not None:
                            raise ValueError(f'The optimizer state in {existing[max(existing)]} is missing or unreadable. '
                                             f'Resume with resume={fallback} and a fresh output_dir.')
                    if not (existing and cfg.resume and Path(cfg.resume).resolve() == existing[max(existing)]):
                        raise ValueError(f'{root} already contains training output. Resume its latest checkpoint '
                                         'or use a fresh output_dir.')
            except (OSError, ValueError) as exc:
                error[0] = str(exc)
        if world > 1:
            dist.broadcast_object_list(error, src=0)
        if error[0] is not None:
            raise RuntimeError(error[0])
        yield


def save_checkpoint(model, optimizer, output_dir, step):
    """Publish the adapter and optimizer together, then retire only older optimizer states."""
    root = Path(output_dir)
    path = root / f'step_{step}'
    existing = checkpoints(root)
    if existing and max(existing) >= step:
        raise FileExistsError(f'{root} already has a checkpoint at or after step {step}.')
    with TemporaryDirectory(prefix='.checkpoint-', dir=root) as temporary:
        staged = Path(temporary) / 'adapter'
        model.save_pretrained(staged)
        torch.save({'step': step, 'optimizer': optimizer.state_dict()}, staged / 'trainer_state.pt')
        staged.rename(path)
    for older in existing.values():
        (older / 'trainer_state.pt').unlink(missing_ok=True)


def main():
    # The KV cache grows by a few columns every block; without expandable segments the allocator fragments and can
    # run out of memory with a quarter of the GPU unused. Read at the first CUDA allocation, so set before any.
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    cfg = load_config(sys.argv[1], sys.argv[2:])
    if 'WORLD_SIZE' in os.environ:               # launched by torchrun
        dist.init_process_group(cfg.dist_backend)
        rank, world = dist.get_rank(), dist.get_world_size()
        device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
        torch.cuda.set_device(device)
    else:
        rank, world, device = 0, 1, torch.device('cuda')
    try:
        with training_output(cfg, rank, world):
            train(cfg, rank, world, device)
    finally:
        if world > 1:
            dist.destroy_process_group()


def train(cfg, rank, world, device):
    accumulation = cfg.blocks_per_step // (cfg.slots_per_gpu * world)
    assert accumulation * cfg.slots_per_gpu * world == cfg.blocks_per_step, \
        'blocks_per_step must be a multiple of slots_per_gpu x GPUs'
    torch.backends.cuda.matmul.allow_tf32 = True  # the fp32 LoRA matmuls run in TF32

    tokenizer, model, family, lora_params = load_model(cfg, device)
    optimizer = torch.optim.AdamW(lora_params, lr=cfg.lr, weight_decay=cfg.weight_decay, fused=True)
    if cfg.resume:                               # the checkpoint's optimizer state and step
        state_path = os.path.join(cfg.resume, 'trainer_state.pt')
        assert os.path.exists(state_path), f'{state_path} not found: only the newest checkpoint keeps the optimizer state'
        state = torch.load(state_path, map_location=device)
        optimizer.load_state_dict(state['optimizer'])
        cfg.start_step = state['step']
    # A continued run draws new prompts, not those of the run's first steps.
    stream = PromptStream(cfg.data, tokenizer, family, cfg.max_prompt_len, cfg.think_prob,
                          cfg.seed + 1000 * rank + 1_000_000 * cfg.start_step)
    slots = Slots(cfg.slots_per_gpu, cfg, family, device)
    if rank == 0:
        print(f'[solospec] {cfg.model} | {world} GPU(s) x {cfg.slots_per_gpu} slots x {accumulation} accumulation '
              f'= {cfg.blocks_per_step} blocks/step | LoRA params {sum(p.numel() for p in lora_params) / 1e6:.1f}M'
              + (f' | resumed from {cfg.resume} at step {cfg.start_step}' if cfg.resume else ''), flush=True)

    last_step = cfg.total_steps if cfg.run_steps is None else min(cfg.total_steps, cfg.start_step + cfg.run_steps)
    if rank == 0 and cfg.resume and cfg.start_step < last_step:
        if Path(cfg.resume).resolve().parent == Path(cfg.output_dir).resolve():
            restore_metrics(cfg.output_dir, cfg.start_step)
    window, window_start = {}, time.time()
    skipped_updates = 0
    for step in range(cfg.start_step + 1, last_step + 1):
        for _ in range(accumulation):
            prompts = slots.refill(model, family, stream, family.eos_id)
            stats = training_step(model, family, slots, cfg, family.eos_id, 1.0 / accumulation)
            stats['prompts'] = prompts
            for key, value in stats.items():
                window[key] = window.get(key, 0) + value
        lr, grad_norm = optimizer_step(optimizer, lora_params, cfg, step, world)
        if not math.isfinite(grad_norm):          # gradients already agree across ranks
            skipped_updates += 1
        window['steps'] = window.get('steps', 0) + 1

        checkpoint_due = step % cfg.save_every == 0 or step == last_step
        if step % cfg.log_every == 0 or step == cfg.start_step + 1 or checkpoint_due:
            keys = sorted(window)
            totals = torch.tensor([float(window[k]) for k in keys], device=device)
            if world > 1:
                dist.all_reduce(totals)
            total = dict(zip(keys, totals.tolist()))
            iterations = total['steps'] * accumulation      # el / ce are summed once per iteration per GPU
            record = {'step': step, 'el': total['el'] / iterations, 'ce': total['ce'] / iterations,
                      'accept_len': total['accept_len'] / total['blocks'], 'lr': lr, 'grad_norm': grad_norm,
                      'skipped_updates': skipped_updates,
                      's_per_step': (time.time() - window_start) / window['steps'],
                      'blocks': int(total['blocks']), 'prompts': int(total['prompts']),
                      'tokens': int(total['tokens']), 'mem_gb': torch.cuda.max_memory_allocated(device) / 1e9}
            if rank == 0:
                print(f"step {step:6d} | el {record['el']:.4f} ce {record['ce']:.4f} | AL {record['accept_len']:.3f}"
                      f" | lr {lr:.2e} gnorm {grad_norm:.3f} skipped {skipped_updates} | {record['s_per_step']:.2f} s/step"
                      f" | blocks {record['blocks']} prompts {record['prompts']} tokens {record['tokens']}"
                      f" | {record['mem_gb']:.1f} GB", flush=True)
                with open(os.path.join(cfg.output_dir, 'metrics.jsonl'), 'a') as f:
                    values = {k: v if math.isfinite(v) else None for k, v in record.items()}
                    f.write(json.dumps(values, allow_nan=False) + '\n')
            window, window_start = {}, time.time()
            skipped_updates = 0

        if rank == 0 and checkpoint_due:
            save_checkpoint(model, optimizer, cfg.output_dir, step)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Subset tier-3 iteration harness: run the production _tier3_batch_task
on a handful of segments (seconds), with per-stage timing + cProfile.
Usage: python iterate_tier3.py [n_segments]"""
import sys, os, time, math, cProfile, pstats, io
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import streaming_kaleidoscope as s
import kaleidoscope_quant as k

ROOT = os.path.dirname(os.path.abspath(__file__))
Q4 = os.path.join(ROOT, 'Qwen4-35B-A3B-Q4_0.gguf')
KAL = os.path.join(ROOT, 'Qwen4-35B-A3B-engram.kal7')
OUT = os.path.join(ROOT, 'iterate_tier3_out.bin')
NSEG = int(sys.argv[1]) if len(sys.argv) > 1 else 8

t0 = time.time()
with open(Q4, 'rb', buffering=0) as fq4:
    qhdr = s.read_gguf_header(fq4)
    q4_by_name = {t['name']: t for t in qhdr['infos']}
    index = s._read_sidecar_index(KAL, qhdr['meta'], qhdr['align'],
                                  [t['name'] for t in qhdr['infos']])
entries = index['entries']
print(f'[setup] header+index {time.time()-t0:.1f}s (binding skipped)', flush=True)

def seg_entries_for(name):
    if name in entries:
        return [entries[name]]
    lst, si = [], 0
    while f'{name}#{si}' in entries:
        lst.append(entries[f'{name}#{si}']); si += 1
    return lst

# dense blk.0 attn + one expert segment: representative mix
wanted = []
for name in ('blk.0.attn_qkv_gate.weight', 'blk.0.ffn_gate_exps.weight',
             'blk.0.attn_output.weight', 'token_embd.weight'):
    if name in q4_by_name:
        wanted.append(name)
tasks = []
for name in wanted:
    qi = q4_by_name[name]
    dims = list(qi['dims']); n = int(math.prod(dims))
    mode = 'q12' if (dims[0] % 256 == 0 and n % 256 == 0) else 'bf16'
    q_tensor_off = qhdr['data_start'] + qi['offset']
    seg_start = 0
    for entry in seg_entries_for(name):
        b48 = entry['blobs']['t_q8']; b4 = entry['blobs']['t_bf16']
        seg_len = int(b48['seg_len'])
        out_off = (seg_start // 256) * 412 if mode == 'q12' else seg_start * 2
        tasks.append((Q4, KAL, OUT, q_tensor_off + (seg_start // 32) * 18,
                      out_off, seg_len, int(b48['offset']), int(b48['len']),
                      int(b4['offset']), int(b4['len']), 1 << 22, mode, name))
        seg_start += seg_len
        if len(tasks) >= NSEG:
            break
    if len(tasks) >= NSEG:
        break
tasks = tasks[:NSEG]
need = 0
for (_p, _k, _o, _q, out_off, seg_len, *_r, mode, _n) in [(t[0], t[1], t[2], t[3], t[4], t[5], t[9], t[10], t[11], t[12]) for t in tasks]:
    need = max(need, out_off + ((seg_len // 256) * 412 if mode == 'q12' else seg_len * 2))
with open(OUT, 'w+b') as f:
    f.truncate(need)

pr = cProfile.Profile()
t0 = time.time()
pr.enable()
res = s._tier3_batch_task(tasks)
pr.disable()
el = time.time() - t0
elems = sum(t[5] for t in tasks)
print(f'[run] {len(tasks)} segs, {elems/1e6:.1f} Melem in {el:.2f}s = {elems/el/1e6:.2f} Melem/s '
      f'-> full 13,464 segs est {el * 13464 / len(tasks) / 60:.1f} min single-thread', flush=True)
st = pstats.Stats(pr, stream=sys.stdout)
st.sort_stats('cumulative')
buf = io.StringIO()
st2 = pstats.Stats(pr, stream=buf).sort_stats('tottime')
st2.print_stats(18)
print(buf.getvalue())
os.remove(OUT)

#!/usr/bin/env python3
"""Per-stage timing of the tier-3 batch loop on one real segment,
using the exact production calls (BodyReader + LIB)."""
import sys, os, time, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import streaming_kaleidoscope as s
import kaleidoscope_quant as k
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
Q4 = os.path.join(ROOT, 'Qwen4-35B-A3B-Q4_0.gguf')
KAL = os.path.join(ROOT, 'Qwen4-35B-A3B-engram.kal7')

with open(Q4, 'rb', buffering=0) as fq4:
    qhdr = s.read_gguf_header(fq4)
    q4_by_name = {t['name']: t for t in qhdr['infos']}
    index = s._read_sidecar_index(KAL, qhdr['meta'], qhdr['align'],
                                  [t['name'] for t in qhdr['infos']])
entries = index['entries']
name = 'blk.0.attn_qkv_gate.weight'
entry = entries[f'{name}#0']
b48, b4 = entry['blobs']['t_q8'], entry['blobs']['t_bf16']
seg_len = int(b48['seg_len'])
qoff = qhdr['data_start'] + q4_by_name[name]['offset']
print(f'segment {name}#0 len={seg_len}', flush=True)

fq = open(Q4, 'rb', buffering=0)
kal48 = open(KAL, 'rb', buffering=0)
kal4 = open(KAL, 'rb', buffering=0)
r48 = s.BodyReader(KAL, b48['offset'] + 18, b48['len'] - 18, handle=kal48)
r4 = s.BodyReader(KAL, b4['offset'] + 18, b4['len'] - 18, handle=kal4)
CH = 1 << 22
acc = {'read_q4': 0.0, 'q4blocks': 0.0, 'kq48': 0.0, 'kal4': 0.0, 'q12enc': 0.0, 'write': 0.0}
fq.seek(qoff)
for s0 in range(0, seg_len, CH):
    m = min(CH, seg_len - s0)
    t = time.time(); q4chunk = s.read_exact_into(fq, (m // 32) * 18); acc['read_q4'] += time.time() - t
    t = time.time(); d4, q4s = k.decode_ggml_q4_0_blocks(q4chunk, m); pred = s.pred_bits(d4); acc['q4blocks'] += time.time() - t
    d8o = np.empty(m // 32, dtype=np.uint16); q8o = np.empty(m, dtype=np.int32)
    r48.ensure(8 * m + 65536); arr48 = r48.set_buf()
    t = time.time()
    rc = s.LIB.decode_kq48_chunk(r48.state.p, s._ptr(pred),
                                 s._ptr(np.ascontiguousarray(d4, dtype=np.float64)),
                                 s._ptr(np.ascontiguousarray(q4s.reshape(-1).astype(np.int32))),
                                 s._ptr(d8o), s._ptr(q8o), m, 256)
    acc['kq48'] += time.time() - t
    assert rc == 0 and not s.LIB.br_error(r48.state.p), f'kq48 rc={rc}'
    r48.consume()
    u16o = np.empty(m, dtype=np.uint16)
    r4.ensure(8 * m + 65536); arr4 = r4.set_buf()
    t = time.time()
    rc = s.LIB.decode_kal4_chunk(r4.state.p, s._ptr(d8o), s._ptr(q8o), s._ptr(u16o), m, 256)
    acc['kal4'] += time.time() - t
    assert rc == 0 and not s.LIB.br_error(r4.state.p), f'kal4 rc={rc}'
    r4.consume()
    nb = m // 256
    enc = np.empty(nb * 412, dtype=np.uint8); ok = np.empty(nb, dtype=np.int32)
    t = time.time()
    rc = s.LIB.q12h_encode_chunk(s._ptr(np.ascontiguousarray(u16o)), m, s._ptr(enc), s._ptr(ok))
    acc['q12enc'] += time.time() - t
    assert rc == 0 and np.all(ok), f'q12h rc={rc}'
tot = sum(acc.values())
for kk, vv in sorted(acc.items(), key=lambda kv: -kv[1]):
    print(f'{kk:10s} {vv:7.3f}s  {seg_len/vv/1e6:8.2f} Melem/s  {100*vv/tot:5.1f}%')
print(f'TOTAL/batch {tot:.3f}s -> full-run single-thread est {tot * 13464 / 60:.1f} min; '
      f'/12 workers ~{tot * 13464 / 12 / 60:.1f} min')

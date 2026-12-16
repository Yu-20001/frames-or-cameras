"""Median handoff send/receive time (ms) per H100 frame-split run (GPU-to-GPU). Usage: python3 paper/scripts/h100_recv.py"""
import json, glob, statistics as st
for f in sorted(glob.glob('experiments/h100/results/h*/d3/*/ho_*.events.jsonl')):
    if '_W-' in f: continue
    ev = [json.loads(l) for l in open(f)]
    rec = [e['recv_ms'] for e in ev if e.get('ev') == 'handoff_recv']
    snd = [e['send_ms'] for e in ev if e.get('ev') == 'handoff_sent']
    print(f"{f.split('/')[3]:24s} {f.split('/')[-2]:10s} {f.split('_')[-1][:-13]:22s} n={len(rec):3d} recv_med={st.median(rec):7.2f} recv_max={max(rec):8.2f} send_med={st.median(snd):5.2f}")

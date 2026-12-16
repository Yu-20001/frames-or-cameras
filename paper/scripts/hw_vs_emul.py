"""Hardware vs single-GPU emulation quality of the same schedule, for every timed setting that has both
(the settings counted by the paper's 'differ from the emulation ... by at most' sentence).
Reads paper/figures/targets.json. Usage: python3 paper/scripts/hw_vs_emul.py"""
import json, statistics as st
d = json.load(open('paper/figures/targets.json'))
rows = []
for sc in ('basketball', 'juggle'):
    for s in d[sc]['settings']:
        if not s.get('main'):
            continue
        by = {x['source']: x for x in s['quality'].get('sources', [])}
        if s['quality']['source'] != 'hardware' or 'emulated' not in by:
            continue
        h, e = by['hardware'], by['emulated']
        cfg = (f"{s['split']} {s['gpus']}: " + (f"{s['cameras']}x{s['steps']}" if s['split'] == 'camera'
               else f"{s['steps']}/{s.get('release')}" + (f" F{s['groups']}" if s.get('groups') else '')) + f" [{s.get('transport') or '-'}]")
        rows.append((sc, cfg, h['test_psnr_cc'] - e['test_psnr_cc'], h['train_psnr'] - e['train_psnr']))
for r in rows:
    print(f"{r[0]:10s} {r[1]:34s} test {r[2]:+.4f}  train {r[3]:+.4f}")
for i, name in ((2, 'test'), (3, 'train')):
    v = [r[i] for r in rows]
    print(f"{name}: n={len(v)} mean {st.mean(v):+.4f} median {st.median(v):+.4f} min {min(v):+.4f} max {max(v):+.4f} "
          f"hardware lower in {sum(x < 0 for x in v)}; max |diff| {max(abs(x) for x in v):.4f}")
# Frame-split rows timed with both handoffs (queue, d2d) share one hardware score; count each schedule once.
uniq = {}
for r in rows:
    uniq.setdefault((r[0], r[1].split(' [')[0]), r)
for i, name in ((2, 'test'), (3, 'train')):
    v = [r[i] for r in uniq.values()]
    print(f"unique schedules, {name}: n={len(v)} mean {st.mean(v):+.4f} median {st.median(v):+.4f} "
          f"min {min(v):+.4f} max {max(v):+.4f} hardware lower in {sum(x < 0 for x in v)}")

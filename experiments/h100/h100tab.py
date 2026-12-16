# Quick table: median frame_interval_s per (seq, tag) for the H100 cluster H100 runs; drops W-* warm-ups and -r<n>.
# Usage: python3 experiments/h100/h100tab.py experiments/h100/results
import json,glob,re,os,statistics as st,sys
root=sys.argv[1]
rows={}
for f in glob.glob(f'{root}/h[148]*_*/d3/*/*.json'):
    d=json.load(open(f)); t=d.get('timing',{})
    fi=t.get('frame_interval_s')
    if fi is None: continue
    seq=f.split('/')[-2]; tag=re.sub(r'-r\d+$','',os.path.basename(f).rsplit('_',1)[1][:-5])
    if tag.startswith('W-'): continue
    rows.setdefault((seq,tag,d.get('sched')),[]).append(fi)
for k in sorted(rows):
    v=rows[k]; print(f'{k[0]:10s} {k[1]:24s} {str(k[2]):22s} n={len(v)} med={st.median(v):7.3f} spread={(max(v)-min(v))/st.median(v)*100:5.2f}%')

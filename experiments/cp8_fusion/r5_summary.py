"""Check CP8 R5 activation and summarize paired measurements."""
import csv
import sys
from pathlib import Path

rows = list(csv.DictReader(Path(sys.argv[1]).open()))
assert len(rows)==len({(r["length"],r["layer"]) for r in rows})==64
for r in rows:
    n,l,t = [int(r[k]) for k in ('length','layer','rows')]
    assert r['parent']=='r4' and r['candidate']=='r5' and r['csa_sha']
    assert int(r['csa_pack']) == int(l in (2,3) and t>=512), r
    assert int(r['packed']) == int(t>=512), r
    assert int(r['score_hits']) == ({32768:1,65536:1,131072:1,262144:2,524288:4}.get(n,0) if l==2 else 0),r
    assert int(r['topk_hits']) == ({260000:2,262144:2,524288:4}.get(n,0) if l==2 else 0),r
    assert int(r['pipe_tiles'])==0 and int(r['hits'])==1
    assert int(r['q_hits'])==int(t>=512) and int(r['linears'])==int(t<=16)
    if int(r['optimized_state_fail']) or int(r['base_state_fail']):
        print("state failures",n,l,r["base_state_fail"],r["optimized_state_fail"])


def summary(label, group):
    b,c,bw,cw = (sum(float(r[k]) for r in group) for k in
                 ('base_ms','optimized_ms','base_wall_ms','optimized_wall_ms'))
    print(label,len(group),sum(float(r['saved_pct'])>0 for r in group),
          f"{b:.3f} {c:.3f} {100*(1-c/b):.3f}% wall {bw:.3f} {cw:.3f} {100*(1-cw/bw):.3f}%",
          sum(int(r['faster_iterations']) for r in group),sum(int(r['repeats']) for r in group),
          'max abs',max(float(r['base_capture_max']) for r in group),
          max(float(r['optimized_capture_max']) for r in group))

changed=[r for r in rows if int(r['csa_pack'])]
summary("all",rows)
summary("changed",changed)
summary("fusion only",[r for r in changed if not int(r['score_hits'])])
summary("fusion and score",[r for r in changed if int(r['score_hits'])])
summary("unchanged",[r for r in rows if not int(r['csa_pack'])])
for l in ('2','3'):
    summary('L'+l,[r for r in changed if r['layer']==l])

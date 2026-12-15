"""Summarize paired, fixed-case resampling. Cross-node variability is not estimated."""
import argparse
import csv
import json
import random
from pathlib import Path
from statistics import median
from accept import groups


def load(path):
    with path.open() as fp:
        results=list(csv.DictReader(fp))
    assert len(results)==len({(x['layer'],x['length']) for x in results})
    for r in results:
        r.update((k,int(r[k])) for k in ('layer','length','rows','repeats'))
        root=Path("../replay-results")/r["job"]
        name=f"length-{r['length']}-v6--layer{r['layer']}--rank"
        devices=[json.loads((root/(name+str(i)+".json")).read_bytes()) for i in range(8)]
        label=r["candidate"]
        for target in ("base","optimized"):
            seq=[x["records"] if target=="base" else x["candidates"][label] for x in devices]
            samples=[max(v["gpu_event_ms"] for v in it) for it in zip(*seq) if not it[0]["warm"]]
            assert len(samples)==r["repeats"] and abs(median(samples)-float(r[target+"_ms"]))<1.e-8
            r[target]=samples
    return results


def stats(rows,draws):
    rng=random.Random(936)
    pairs=[(x["base"],x["optimized"]) for x in rows]
    a,b=[sum(median(q) for q in sample) for sample in zip(*pairs)]
    outcomes=[]
    for _ in range(draws):
        x0=x1=0
        for u,v in pairs:
            idx=rng.choices(range(len(u)),k=len(u))
            x0+=median(u[i] for i in idx)
            x1+=median(v[i] for i in idx)
        outcomes.append(100*(1-x1/x0))
    outcomes.sort()
    def percentile(f):
        return outcomes[int(f*(draws-1))]
    omitted=[100*(1-(b-median(v))/(a-median(u))) for u,v in pairs] if len(rows)>1 else []
    return dict(cases=len(rows),base_ms=a,trial_ms=b,delta_ms=a-b,saved_pct=100*(1-b/a),
                case_wins=sum(median(u)>median(v) for u,v in pairs),
                iter_wins=sum(x>y for u,v in pairs for x,y in zip(u,v)),
                iterations=sum(len(u) for u,v in pairs),
                p025=percentile(.025),p50=percentile(.5),p975=percentile(.975),
                omit_min=min(omitted,default=None),omit_max=max(omitted,default=None),
                max_trial_increment=max(int(r["trial_increment_bytes"]) for r in rows),
                max_workspace=max(int(r["workspace_bytes"]) for r in rows))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("csv",type=Path,nargs="+")
    p.add_argument("--draws",type=int,default=5000)
    p.add_argument("--save",type=Path)
    a=p.parse_args()
    report=[]
    for f in a.csv:
        for tag,rows in groups(load(f)):
            if not rows:
                continue
            s=stats(rows,a.draws)
            print(f.stem,tag,*[round(s[k],3) for k in ("base_ms","trial_ms","saved_pct","p025","p975")])
            report.append(dict(test=f.stem,group=tag,draws=a.draws,**s))
    if a.save:
        with a.save.open("w",newline="") as fp:
            w=csv.DictWriter(fp,fieldnames=report[0],lineterminator="\n")
            w.writeheader()
            w.writerows(report)

"""Summarize paired, fixed-case resampling. Cross-node variability is not estimated."""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import median
from accept import groups


def load(path, iterations=None):
    grouped=defaultdict(list)
    if iterations is not None:
        with iterations.open() as fp:
            for x in csv.DictReader(fp):
                if x["test"]==path.stem:
                    grouped[x["job"],x["length"],x["layer"]].append(x)
    with path.open() as fp:
        results=list(csv.DictReader(fp))
    assert len(results)==len({(x['layer'],x['length']) for x in results})
    for r in results:
        if iterations is not None:
            pairs=grouped.pop((r["job"],r["length"],r["layer"]))
            assert len(pairs)==int(r["repeats"])==9
            assert sorted(int(x["iteration"]) for x in pairs) in (list(range(5,14)),list(range(20,29)))
            r["first_slot"]=min(int(x["iteration"]) for x in pairs)%2
            for x in pairs:
                assert x["T"]==r["rows"] and x["parent"]==r["parent"]
                assert x["first"]==("r8" if int(x["iteration"])%2 else x["parent"])
        r.update((k,int(r[k])) for k in ('layer','length','rows','repeats'))
        if iterations is not None:
            for label in ("base","optimized"):
                for name in (label,label+"_wall"):
                    values=[float(x[name+"_ms"]) for x in sorted(pairs,key=lambda x:int(x["iteration"]))]
                    assert median(values)==float(r[name+"_ms"]) and min(values)>0
                    if name==label:
                        r[label]=values
            continue
        root=Path("../replay-results")/r["job"]
        name=f"length-{r['length']}-v6--layer{r['layer']}--rank"
        devices=[json.loads((root/(name+str(i)+".json")).read_bytes()) for i in range(8)]
        slots=[[it["slot"] for it in d["records"] if not it["warm"]] for d in devices]
        r["first_slot"]=slots[0][0]
        assert all(s==[(r["first_slot"]+i)%2 for i in range(9)] for s in slots)
        label=r["candidate"]
        for target in ("base","optimized"):
            seq=[x["records"] if target=="base" else x["candidates"][label] for x in devices]
            samples=[max(v["gpu_event_ms"] for v in it) for it in zip(*seq) if not it[0]["warm"]]
            assert len(samples)==r["repeats"] and abs(median(samples)-float(r[target+"_ms"]))<1.e-8
            r[target]=samples
    assert not grouped
    return results


def order_check(rows):
    # Within each order, give each case the same weight as in the main sum.
    result={}
    for slot,label in enumerate(("base_first","trial_first")):
        groups=[(r["base"][start::2],r["optimized"][start::2])
                for r in rows for start in [slot ^ r["first_slot"]]]
        a,b=[sum(median(v) for v in col) for col in zip(*groups)]
        result[label+"_pairs"]=sum(len(x) for x,_ in groups)
        result[label+"_saved_pct"]=100*(1-b/a)
    assert result["base_first_pairs"]+result["trial_first_pairs"]==len(rows)*9
    return result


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
                max_workspace=max(int(r["workspace_bytes"]) for r in rows),**order_check(rows))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Validation requires assertions")
    p=argparse.ArgumentParser()
    p.add_argument("csv",type=Path,nargs="+")
    p.add_argument("--draws",type=int,default=5000)
    p.add_argument("--iterations",type=Path,help="Offline export from iterations.py")
    p.add_argument("--save",type=Path)
    a=p.parse_args()
    report=[]
    for f in a.csv:
        for tag,rows in groups(load(f,a.iterations)):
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

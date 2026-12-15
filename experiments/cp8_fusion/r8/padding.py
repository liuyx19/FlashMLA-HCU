"""Unmasked padding diagnostics, including both pair orders and native repeat checks."""
from pathlib import Path
from collections import Counter
import json
import csv
import sys


def stats(job,case="length-262147-v6--layer2"):
    folder=Path("../replay-results")/f"fusion-{job}"
    assert (folder/"summary.json").exists()
    paths=sorted(folder.glob(case+"--rank*.json"))
    assert len(paths)==8
    agg={}
    opts=None
    for p in paths:
        data=json.loads(p.read_bytes())
        options=" ".join(k[7:]+"="+v for k,v in sorted(data["r8_options"].items())
                         if k!="CP8_R8_TRACE")
        if opts is None:
            opts=options
        assert options==opts
        for seq in (data["records"],data["candidates"]["r8"]):
            for rec in seq:
                assert rec["finite"]
                diag=rec["tail"]
                n=rec["real_rows"]
                assert n==3 if case=="length-262147-v6--layer2" else 0<=n<=len(diag["output"])
                for label,index in (("real",slice(n)),("pad",slice(n,None))):
                    if not diag["output"][index]:
                        continue
                    key=(rec["variant"],rec["slot"],label)
                    a=agg.setdefault(key,Counter())
                    g=rec["capture_"+label]
                    a["peak"]=max(g,a["peak"])
                    a["measured_peak"]=max(a["measured_peak"],0 if rec["warm"] else g)
                    a["compared"]+=1
                    a["rows"]+=len(diag["output"][index])
                    a["identical_input_repeat_diffs"]+=sum(diag["same_rows"][index])
                    for what in ("query","ids","kv","attention","lse","output"):
                        a[what]+=sum(e!=0 for e in diag[what][index])
                    a["length_min"]=min(a.get("length_min",10**8),min(diag["lengths"][index]))
                    a["length_max"]=max(a["length_max"],max(diag["lengths"][index]))
    for (variant,slot,label),a in sorted(agg.items()):
        yield dict(job=job,options=opts,variant=variant,slot=slot,group=label,**a)


if __name__=="__main__":
    if sys.argv[1]=="--cases":
        job=sys.argv[2]
        folder=Path("../replay-results")/f"fusion-{job}"
        cases=sorted(p.name.split("--rank")[0] for p in folder.glob("*--rank0.json"))
        rows=[dict(case=case,**r) for case in cases for r in stats(job,case)]
        assert rows and len(rows)==8*len(cases)
        for r in rows:
            print(*[r[k] for k in ("case","variant","slot","group","rows","peak",
                    "identical_input_repeat_diffs","query","ids","kv","attention","output")])
        with Path(sys.argv[3]).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        sys.exit(0)
    rows=[r for job in sys.argv[1:] for r in stats(job)]
    assert len(rows)==8*(len(sys.argv)-1)
    for r in rows:
        if r["group"]=="pad":
            print(r["job"],r["variant"],r["slot"],r["peak"],r["measured_peak"],r["query"],r["ids"],r["kv"])
    with Path("docs/results/cp8-r8-padding.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

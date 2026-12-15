"""Audit per-rank output differences without pooling numerical or padding anomalies."""
import argparse
import csv
import json
import math
from pathlib import Path
from collections import Counter


def analyze(job,data,case):
    parent=case["parent"]
    records=data["records"]
    trial=data["candidates"]["r8"]
    assert len(trial)==len(records) in (14,29)
    assert data["case"]=="length-{}-v6/layer{}".format(case["length"],case["layer"])
    assert 0<=data["rank"]<8
    out={"job":job,"parent":parent,"length":int(case["length"]),"layer":int(case["layer"]),
         "rank":data["rank"],"T":int(case["rows"]),"real":records[0]["real_rows"]}
    out["pad"]=out["T"]-out["real"]
    changed=Counter()
    vals={}
    for i,(a,b) in enumerate(zip(records,trial)):
        assert a["slot"]==i%2 and b["slot"]==1-i%2
        assert a["variant"]==parent and b["variant"]=="r8"
        assert a["iteration"]==b["iteration"]==i
        assert a["warm"]==b["warm"]==(i<len(trial)-9)
        assert a["real_rows"]==b["real_rows"]==out["real"]
        assert a["shape"]==b["shape"]==[out["T"],5120]
        assert a["finite"] and b["finite"]
        for obj,name in ((a,"ref"),(b,"opt")):
            state=obj.get("persistent_state")
            assert (state is not None)==(i==0 or i==len(trial)-1)
            if state:
                changed[name+"_state"]+=int(not state["passed"])
        for area in ("real","pad"):
            av,bv=a["capture_"+area],b["capture_"+area]
            pv=max(a["pair_"+area],b["pair_"+area])
            assert min(a["pair_"+area],b["pair_"+area])==0
            for name,val in (("ref",av),("opt",bv),("pair",pv)):
                key=area+"_"+name
                assert math.isfinite(val) and val>=0
                out[key+"_all"]=max(out.get(key+"_all",0),val)
                if not a["warm"]:
                    vals.setdefault(key,[]).append(val)
            if not a["warm"]:
                changed[area+"_higher"]+=int(bv>av)
                changed[area+"_lower"]+=int(av>bv)
    for key,seq in vals.items():
        assert len(seq)==9
        out[key+"_max"]=max(seq)
        out[key+"_nonzero"]=sum(x>0 for x in seq)
        out[key+"_distinct"]=len(set(seq))
    out.update(changed)
    return out


def read(source):
    with source.open() as f:
        cases=list(csv.DictReader(f))
    assert len(cases)==64
    rows=[]
    for case in cases:
        assert case["job"].startswith("fusion-") and case["job"][7:].isdigit()
        base=Path("../replay-results")/case["job"]
        key=f'length-{case["length"]}-v6--layer{case["layer"]}'
        group=[]
        for rank in range(8):
            data=json.loads((base/f"{key}--rank{rank}.json").read_bytes())
            r=analyze(case["job"],data,case)
            assert r["rank"]==rank
            group.append(r)
        for area in ("real","pad"):
            assert sum(r[area] for r in group)==int(case[area+"_rows"])
            for name,field in (("ref","base"),("opt","trial"),("pair","pair")):
                assert max(r[area+"_"+name+"_all"] for r in group)==float(case[field+"_"+area])
        rows.extend(group)
    assert len(set((r["length"],r["layer"],r["rank"]) for r in rows))==512
    return rows


def report(rows):
    for layer in (0,2,3,24):
        for area in ("real","pad"):
            rs=[r for r in rows if r["layer"]==layer and r[area]>0]
            ref,opt,pair=(area+"_"+k+"_max" for k in ("ref","opt","pair"))
            print(layer,area,"ranks",len(rs),"max",*[max((r[k] for r in rs),default=0)
                  for k in (ref,opt,pair)],"pairs",sum(r[area+"_pair_nonzero"] for r in rs),
                  "larger/smaller",sum(r[opt]>r[ref] for r in rs),sum(r[opt]<r[ref] for r in rs),
                  "new",sum(r[opt]>0==r[ref] for r in rs))
            if layer in (0,24) and area=="real":
                assert not any(r[opt] or r[ref] or r[pair] for r in rs)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Use Python with assertions enabled")
    parser=argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("--save",type=Path)
    args=parser.parse_args()
    rows=read(args.source)
    report(rows)
    if args.save:
        with args.save.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

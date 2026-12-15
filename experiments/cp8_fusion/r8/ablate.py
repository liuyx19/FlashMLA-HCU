"""Check one-factor toggles in two R7-controlled runs on one allocation."""
from accept import read
import csv
import json
from pathlib import Path
import sys


def compare(job,flag,control=None):
    sets=[]
    for key in ("off","on"):
        run=Path(f"../replay-results/fusion-{job}-{key}")
        assert (run/"summary.json").exists()
        rows=read([run],False)
        arm={(r["layer"],r["length"]):r for r in rows}
        assert len(rows)==len(arm)>0
        sets.append(arm)
    a,b=sets
    assert a.keys()==b.keys()
    for k,row in a.items():
        match=b[k]
        for field in ("r7_options","rows","real_rows","pad_rows","repeats","parent","candidate","sha256"):
            assert row[field]==match[field],field
        assert row["parent"]=="r7" and row["candidate"]=="r8"
        cfg=json.loads(match["r8_options"])
        value=cfg.pop(flag)
        if control is not None:
            assert value!=control
            cfg[flag]=control
        assert json.loads(row["r8_options"])==cfg
        for run in (row,match):
            assert not run["fallback_bands"] and not any(
                "fallback" in h for h in json.loads(run["r8_paths"]))
        r0,t0=row["base_ms"],row["optimized_ms"]
        r1,t1=match["base_ms"],match["optimized_ms"]
        yield dict(job=job,feature=flag,enabled=value,layer=k[0],length=k[1],r7_off=r0,off=t0,
                   r7_on=r1,on=t1,delta=t0-t1,adjusted_ms=(r1-t1)-(r0-t0),
                   off_paths=row["r8_paths"],on_paths=match["r8_paths"])


if __name__=="__main__":
    rows=list(compare(sys.argv[1],sys.argv[2],*sys.argv[4:]))
    with Path(sys.argv[3]).open("w",newline="") as f:
        csvout=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        csvout.writeheader()
        csvout.writerows(rows)
    for field in ("r7_off","off","r7_on","on","delta","adjusted_ms"):
        print(field,round(sum(r[field] for r in rows),5))

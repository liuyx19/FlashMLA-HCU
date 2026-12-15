"""Compute per-rank kernel unions and launch/collective statistics inside the aligned span."""
import csv
from pathlib import Path
from statistics import median
from collections import defaultdict
import sys
from trace_cost import capture,trace,union


def parse(folder):
    for path in sorted(folder.glob("rank*/*.trace.json")):
        row,collectives=trace(path)
        kernels=[x for x in capture(path) if x.get("cat")=="kernel"]
        names={"score":"bf16_fp4_persistent","prefix":"prefix_bound",
               "selector":"select512","attn":"sparse_attn_fwd","wqb":"expand",
               "woa":"grouped_mm","combine":"flash_fwd_mla_combine","gemv":"tail_mm"}
        row["rank"]=int(path.parent.name[4:])
        row["job"]=int(folder.name.split("-")[1])
        for stage,match in names.items():
            row[stage]=round(union(x for x in kernels if match in x["name"]),3)
        row["net_comm"]=round(row["comm"]-row["overlap"],3)
        yield row,collectives


def table(job,tag):
    data=list(parse(Path("../replay-results")/f"fusion-{job}"))
    assert len(data)==32,len(data)
    costs=[]
    calls=[]
    grouped=defaultdict(list)
    for row,coll in data:
        grouped[row["case"]].append(row)
        costs.append(row)
        calls.extend(dict(**x,rank=row["rank"],job=job) for x in coll)
    for case,group in grouped.items():
        assert {r["rank"] for r in group}==set(range(8))
        print(tag,case,*(round(median(r[key] for r in group),2)
                         for key in ("span","gaps","comm","net_comm","score","prefix","selector",
                                     "launch_median","dtoh_before_transfer")))
    for kind,rows in (("cost",costs),("collectives",calls)):
        with Path(f"docs/results/cp8-r8-aligned-{tag}-{kind}.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__=="__main__":
    for job,tag in zip(sys.argv[1:],("r7","r8")):
        table(job,tag)

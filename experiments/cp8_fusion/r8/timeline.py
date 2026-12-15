"""Analyze one rank's diagnostic trace. Union over streams for device gaps."""
import argparse
import collections
import csv
import json
from pathlib import Path


def summarize(p):
    data = json.loads(p.read_bytes())["traceEvents"]
    ops = sorted((a for a in data if a.get("cat") in {"kernel","gpu_memcpy","gpu_memset"}
                  and a.get("ph")=="X"),key=lambda x:x["ts"])
    rows=[]
    if not ops:
        raise ValueError(p)
    origin = last = ops[0]["ts"]
    for event in ops:
        start,us = event["ts"],event["dur"]
        args=event.get("args",{})
        rows.append(dict(case=p.name.split(".")[0],kernel=event["name"],
                         stream=args.get("stream",event.get("tid")),
                         start_us=round(start-origin,3),us=round(us,3),
                         gap_us=round(max(0,start-last),3),
                         bytes=args.get("bytes",""),grid=str(args.get("grid","")),
                         block=str(args.get("block","")),regs=args.get("registers per thread",""),
                         occupancy=args.get("est. achieved occupancy %","")))
        last=max(last,start+us)
    host=collections.Counter()
    for x in data:
        if x.get("cat")=="cuda_runtime":
            host[x["name"]]+=x.get("dur",0)
    print(p.name,len(ops),"device span/gaps us", round(last-origin,2),
          round(sum(x["gap_us"] for x in rows),2),
          [(k,round(v,1)) for k,v in host.most_common(4)])
    return rows


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("--csv",type=Path)
    ap.add_argument("--show")
    args=ap.parse_args()
    folder=Path("../replay-results")/("fusion-"+args.job)
    records=[]
    for p in sorted(folder.glob("*.trace.json")):
        rows=summarize(p)
        records+=rows
        if args.show and p.stem.endswith(args.show+".trace"):
            for x in rows:
                print(x["stream"],round(x["gap_us"]),round(x["us"]),x["kernel"][:48])
    if args.csv:
        assert len({x["case"] for x in records})==4
        with args.csv.open("w") as fp:
            writer=csv.DictWriter(fp,records[0].keys(),lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)

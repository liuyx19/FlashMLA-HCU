"""Aggregate nested diagnostic markers. Durations in ms, per rank and repetition."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys


def segments(record):
    records=record["r8_edges"]
    root=("",0,-1,0,record["gpu_event_ms"],0,record["wall_ms"])
    for i,(name,stream,depth,a,b,x,y) in enumerate([root,*records]):
        assert x<=y and a<=b+0.001
        dev=host=0.
        for _,s,d,p,q,l,r in records[i:]:
            if d<=depth:
                break
            if d==depth+1:
                host+=r-l
            if (s==stream or depth<0) and d==depth+1:
                dev+=max(0.,min(q,b)-max(p,a))
        yield name or "total",depth,a,b-a,x,y-x,b-a-dev,y-x-host


def collect(job):
    folder=Path(f"../replay-results/fusion-{job}")
    assert (folder/"summary.json").exists()
    groups=defaultdict(list)
    for path in sorted(folder.glob("*--rank0.json")):
        case=path.name.split("--rank")[0]
        for rank in range(8):
            info=json.loads(path.with_name(path.name.replace("rank0.",f"rank{rank}.")).read_text())
            for records in (info["records"],info["candidates"]["r8"]):
                for row in records:
                    if row["warm"]:
                        continue
                    assert row["finite"] and row["r8_edges"]
                    seen=defaultdict(int)
                    for name,depth,*values in segments(row):
                        key=(case,row["variant"],name,seen[name],depth)
                        groups[key].append(values)
                        seen[name]+=1
    for key,values in sorted(groups.items()):
        yield (job,*key,len(values),*[round(median(col),5) for col in zip(*values)])


if __name__=="__main__":
    data=list(collect(sys.argv[1]))
    assert data
    with Path(sys.argv[2]).open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow("job case version stage index depth count gpu_start gpu host_start host same_stream_exclusive host_exclusive".split())
        writer.writerows(data)
    print(len(data),"series")

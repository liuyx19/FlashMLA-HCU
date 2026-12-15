"""Compare metadata fingerprints from independent snapshots, without replaying saved data."""
from collections import defaultdict,Counter
from pathlib import Path
import csv
import json
import re
import sys


def compare(job):
    folder=Path("../replay-results")/f"fusion-{job}"
    data=defaultdict(dict)
    for p in folder.glob("*.kv"):
        n,layer,label,rank=re.fullmatch(r"length-(\d+)-v6-layer(\d+)-(r[78])-rank(\d+).kv",p.name).groups()
        for info in json.loads(p.read_bytes()):
            if info["fn"]!="fingerprint":
                continue
            by=data[int(n),label,int(rank),info["parameter"]]
            by[int(layer),info["file"]]=(info["shape"],info["dtype"],info["bytes"],info["sha256"])
    for (n,label,rank,key),by in sorted(data.items()):
        def same(a,b):
            return int(by[a]==by[b]) if a in by and b in by else None
        yield dict(job=job,length=n,version=label,rank=rank,name=key,
                   nbytes=next(iter(by.values()))[2],
                   full_static=same((2,"input"),(2,"output")),
                   from_full=same((2,"output"),(3,"input")),
                   reuse_static=same((3,"input"),(3,"output")),
                   end_equal=same((2,"output"),(3,"output")))


if __name__=="__main__":
    rows=list(compare(sys.argv[1]))
    print(len(rows))
    for name in sorted(set(x["name"] for x in rows)):
        print(name,Counter((x["full_static"],x["from_full"],x["reuse_static"],x["end_equal"])
                           for x in rows if x["name"]==name))
    if len(sys.argv)>2:
        assert len(rows)==4*2*8*5
        assert all(None not in row.values() for row in rows)
        assert all(len(set(x["rank"] for x in rows if x["version"]==v))==8 for v in ("r7","r8"))
        with open(sys.argv[2],"w",newline="") as f:
            out=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
            out.writeheader()
            out.writerows(rows)

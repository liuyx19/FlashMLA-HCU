"""Collect byte-level differences for repeats on identical CSA device inputs."""
from pathlib import Path
import csv
import json
import sys


def read(job):
    folder=Path(f"../replay-results/fusion-{job}")
    assert (folder/"summary.json").is_file()
    names=("order","int8","scales","maximum","lse")
    seen=set()
    for file in sorted(folder.glob("*--rank*.json")):
        data=json.loads(file.read_bytes())
        k=data["case"],data["rank"]
        assert k not in seen and 0<=k[1]<8
        seen.add(k)
        for name,seq in (("r7",data["records"]),("r8",data["candidates"]["r8"])):
            repeats=seq[0]["csa_repeats"]
            assert seq[0]["warm"] and seq[0]["variant"]==name and len(repeats)==8
            assert all(v["finite"] and "csa_repeats" not in v for v in seq[1:])
            for i,r in enumerate(repeats):
                assert set(names)==r.keys() and min(r.values())>=0
                yield dict(job=job,case=k[0],rank=k[1],variant=name,trial=i,
                           **{n:r[n] for n in names})
    assert seen and len(seen)==8*len({case for case,rank in seen})


if __name__=="__main__":
    job=int(sys.argv[1])
    results=list(read(job))
    for v in ("r7","r8"):
        subset=[r for r in results if r["variant"]==v]
        print(v,len(subset),{k:sum(r[k]>0 for r in subset) for k in list(subset[0])[5:]})
    with Path(sys.argv[2]).open("w",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=results[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)

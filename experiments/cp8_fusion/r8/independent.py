"""Inspect separate-process memory recordings and standalone correctness."""
import argparse
import csv
import json
from pathlib import Path
from collections import Counter
from accept import check_failure


def examine(job,variant,paired):
    folder=Path("../replay-results")/f"fusion-{job}{'-'+variant if paired else ''}"
    assert (folder/"summary.json").exists(),folder
    found={}
    for p in sorted(folder.glob("*--rank*.json")):
        data=json.loads(p.read_bytes())
        name=data["case"]
        assert not data["candidates"]
        assert data["r7_options"].get("CP8_R7_KEEP_CACHE")=="1"
        assert data["rank"] not in found.setdefault(name,set())
        found[name].add(data["rank"])
        seq=data["records"]
        assert sum("persistent_state" in s for s in seq)==2
        for warm in (1,0):
            run=[s for s in seq if s["warm"]==warm]
            assert run
            failures=0
            hits=Counter()
            for s in run:
                assert s["variant"]==variant and s["finite"]
                assert 0<s["torch_before_bytes"]<=s["torch_peak_bytes"]
                state=s.get("persistent_state")
                if state and not state["passed"]:
                    check_failure(data,s,state)
                    failures+=1
                if variant=="r8":
                    hits.update(s["r8_hits"])
                assert not any("fallback" in path for path in hits)
            yield dict(job=job,version=variant,case=name,rank=data["rank"],warm=warm,
                       T=run[0]["shape"][0],num=len(run),
                       before=max(s["torch_before_bytes"] for s in run),
                       peak=max(s["torch_peak_bytes"] for s in run),
                       extra=max(s["torch_peak_bytes"]-s["torch_before_bytes"] for s in run),
                       workspace=max(s["r7_workspace_bytes"] for s in run),
                       out_max=max(s["max_abs"] for s in run),state_failures=failures,
                       paths=json.dumps(hits,sort_keys=True))
    assert found and all(v==set(range(8)) for v in found.values())


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    parser=argparse.ArgumentParser()
    parser.add_argument("job",type=int)
    parser.add_argument("output",type=Path)
    parser.add_argument("--single",action="store_true")
    args=parser.parse_args()
    versions=("r8",) if args.single else ("r7","r8")
    data=[r for tag in versions for r in examine(args.job,tag,not args.single)]
    for name in sorted({r["case"] for r in data}):
        for v in versions:
            rows=[r for r in data if r["case"]==name and r["version"]==v and not r["warm"]]
            assert len(rows)==8
            print(name,v,*[round(max(r[k] for r in rows)/2**20,2) for k in
                            ("before","peak","extra","workspace")],sum(r["state_failures"] for r in rows))
    with args.output.open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=data[0],lineterminator="\n")
        out.writeheader()
        out.writerows(data)

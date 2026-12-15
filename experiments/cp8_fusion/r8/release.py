"""Cross-check the three formal pairs after their separate accept.py checks."""
import argparse
import csv
import json
from pathlib import Path
import re
import sys


def restore_limit(versions):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"r7"))
    import isa
    path=Path("build/libr8_spread_twin.so")
    rows=list(isa.inspect(path))
    assert {r["sha256"] for r in rows}=={versions["r8_spread_twin"]}
    text=(isa.out/(path.stem+".meta")).read_text()
    limits={}
    for block in text.split("  - .args:")[1:]:
        sym=re.search(r"\.name:\s+(_Z\S+)",block)
        limit=re.search(r"\.max_flat_workgroup_size:\s+(\d+)",block)
        if sym and limit:
            limits[sym[1]]=int(limit[1])
    assert len(limits)==2 and any("restore" in k for k in limits)
    assert all(v>=256 for v in limits.values()),limits
    return limits


def collect(paths):
    versions={}
    configurations={}
    cases={}
    jobs=set()
    for mode,path in zip(("warm","clean","baseline"),paths):
        with path.open() as f:
            rows=list(csv.DictReader(f))
        keys=[(int(r["length"]),int(r["layer"])) for r in rows]
        assert len(rows)==len(set(keys))==64
        group={r["job"] for r in rows}
        assert len(group)==8 and group.isdisjoint(jobs)
        jobs.update(group)
        for key,r in zip(keys,rows):
            assert r["candidate"]=="r8" and r["repeats"]=="9"
            assert r["parent"]==("baseline" if mode=="baseline" else "r7")
            shape=tuple(r[k] for k in ("rows","real_rows","pad_rows","row_sources"))
            record=cases.setdefault(key,dict(shape=shape))
            assert record["shape"]==shape,(key,mode)
            record[mode]=r
            for name in ("r7_options","r8_options"):
                opts=json.loads(r[name])
                if name=="r8_options":
                    assert opts.pop("CP8_R8_TEST","warm")==mode
                    assert not any(k in opts for k in ("CP8_R8_STAGE","CP8_R8_TRACE"))
                else:
                    assert opts.pop("CP8_R7_KEEP_CACHE",None)==("1" if mode=="warm" else None)
                assert configurations.setdefault(name,opts)==opts,(mode,name)
            for rank in range(8):
                file=Path("../replay-results")/r["job"]/f"length-{key[0]}-v6--layer{key[1]}--rank{rank}.json"
                data=json.loads(file.read_bytes())
                assert data["rank"]==rank and data["case"]==f"length-{key[0]}-v6/layer{key[1]}"
                stamps={k:data[k] for k in ("pack_library_sha256","flashmla_library_sha256",
                        "flashmla_source_revision","indexer_score_sha256","order_sha256")}
                stamps["chain"]=data["chain_source"]["sha256"]
                for gen in ("r7","r8"):
                    stamps.update({gen+"_"+n:h for n,h in data[gen+"_libraries"].items()})
                for n,h in stamps.items():
                    assert versions.setdefault(n,h)==h,(file,n)
                assert not any(it.get("r8_hits") for it in data["records"]),file
                if mode=="baseline":
                    assert not any(it.get("r7_hits") or it.get("r6_tuned") for it in data["records"]),file
    assert len(cases)==64
    return cases,versions,configurations


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Validation requires assertions")
    p=argparse.ArgumentParser()
    p.add_argument("pairs",nargs=3,type=Path,metavar="CSV",help="warm clean baseline")
    p.add_argument("--save",type=Path)
    a=p.parse_args()
    cases,versions,config=collect(a.pairs)
    assert config["r8_options"].get("CP8_R8_RESTORE")=="twin"
    limits=restore_limit(versions)
    print(len(cases),"cases,",len(versions),"matching identities, chain",versions["chain"])
    if a.save:
        a.save.write_text(json.dumps(dict(config=config,versions=versions,workgroup_limits=limits,
            jobs={m:sorted({r[m]["job"] for r in cases.values()}) for m in ("warm","clean","baseline")}),
            indent=2,sort_keys=True)+"\n")

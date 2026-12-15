"""Recompute and audit paired CP8 R8 releases. Invoke from the source root."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"r7"))
from results import read, validate, aggregate


LARGE={130000,131072,260000,262144,524288}
RESULTS=Path("docs/results")


def groups(rows):
    yield "all",rows
    for layer in (0,2,3,24):
        yield f"L{layer}",[x for x in rows if x["layer"]==layer]
    yield "long",[x for x in rows if x["layer"]==2 and x["length"] in LARGE]
    yield "N>=130000",[x for x in rows if x["layer"]==2 and x["length"]>=130000]
    for lo,hi in ((1,16),(17,1025),(1026,4096)):
        yield f"{lo}-{hi}",[x for x in rows if lo<=x["rows"]<=hi]


def check_failure(data,item,state):
    assert data["rank"]==0 and data["case"] in {
        f"length-{n}-v6/layer2" for n in (4099,8193,16385)},(data["case"],item["variant"],state)
    assert state["failures"]
    for issue in state["failures"]:
        assert issue["path"]=="state['kv'][2][0]" and issue["reason"]=="different-bytes",issue
        assert issue["dtype"]=="torch.uint8" and issue["shape"][1]==74880,issue
        assert issue["spans"] and all(0<=s["first"]<=s["last"]<74880 for s in issue["spans"]),issue


def verify(folders,rows,mode):
    validate(rows,folders)
    parent="baseline" if mode=="baseline" else "r7"
    assert {r["parent"] for r in rows}=={parent}
    assert {r["candidate"] for r in rows}=={"r8"}
    with (RESULTS/"cp8-r7-warm.csv").open() as f:
        prior={(int(r["layer"]),int(r["length"])):r for r in csv.DictReader(f)}
    assert {(r["layer"],r["length"]) for r in rows}==set(prior)
    opts=json.loads(next(iter(prior.values()))["r7_options"])
    if mode!="warm":
        opts.pop("CP8_R7_KEEP_CACHE")
    assert all(json.loads(r["r7_options"])==opts for r in rows)
    assert len({r["r8_options"] for r in rows})==1
    trial=json.loads(rows[0]["r8_options"])
    if trial.get("CP8_R8_RESTORE")=="twin":
        for folder in folders:
            log=Path("build")/("cp8-"+folder.name.split("-")[-1]+".log")
            assert b"larger than launch bounds" not in log.read_bytes(),log
    assert trial.get("CP8_R8_TEST","warm")==mode
    assert not {"CP8_R8_NORM_CHECK","CP8_R8_TRACE","CP8_R8_DEVICE",
                "CP8_R8_EDGES","CP8_R8_BANDS","CP8_R8_RANGE"} & trial.keys()
    versions=Counter()
    errors=Counter()
    counts=Counter()
    maxima=Counter()
    builds={}
    for folder in folders:
        assert not any(folder.glob("*.trace.json")) and not any(folder.glob("*.kv"))
        for p in folder.glob("*--rank*.json"):
            data=json.loads(p.read_bytes())
            versions[data["chain_source"]["sha256"]]+=1
            assert data["pack_library_sha256"]=="96cb40383e8fb545544b7858025d0ffc3475f4a07dd55cfa977d20541b6d86cd"
            for generation in ("r7","r8"):
                for name,digest in data[generation+"_libraries"].items():
                    path=Path("build")/f"lib{generation}_{name}.so"
                    assert builds.setdefault(path,digest)==digest,(p,path)
            for variant,seq in ((parent,data["records"]),("r8",data["candidates"]["r8"])):
                assert len(seq) in (14,29)
                for i,item in enumerate(seq):
                    assert i==item["iteration"] and item["warm"]==(i<len(seq)-9)
                    assert not {"stages","tail","r8_edges","csa_repeats"} & item.keys()
                    assert item["shape"][1]==5120
                    assert item["finite"] and item["variant"]==variant
                    counts["warm" if item["warm"] else "measured"]+=1
                    state=item.get("persistent_state")
                    if state:
                        counts["state"]+=1
                        if not state["passed"]:
                            check_failure(data,item,state)
                            errors[variant,data["case"]]+=1
                    if not item["warm"]:
                        for metric in ("capture_real","capture_pad","pair_real","pair_pad"):
                            name=variant+"_"+metric
                            maxima[name]=max(maxima[name],item[metric])
    assert counts=={"measured":9216,"warm":7040,"state":2048},counts
    assert len(versions)==1 and sum(versions.values())==512,versions
    if trial.get("CP8_R8_PROJECTIONS")=="v2":
        # The front graph subsumes tail_v2 on eligible rows. Only the
        # front and output kernels are mandatory on the fixed test suite.
        assert {Path("build/libr8_joint_v2.so"),Path("build/libr8_front.so")}<=builds.keys()
        assert not {Path("build/libr8_joint.so"),Path("build/libr8_tail.so")} & builds.keys()
    if trial.get("CP8_R8_RESTORE")=="twin":
        assert Path("build/libr8_spread_twin.so") in builds
        assert Path("build/libr8_spread.so") not in builds
    for lib,digest in builds.items():
        assert hashlib.sha256(lib.read_bytes()).hexdigest()==digest,lib
    print("versions",versions,"coverage",counts,"options",trial)
    print("measured maxima",dict(maxima),"KV failures",dict(errors))
    print("checked libraries",sorted(str(k) for k in builds))
    for r in rows:
        k=r["layer"],r["length"]
        assert r["hits"]==1 and r["changed_rank_iterations"]==72,k
        old=prior[k]
        assert all(int(old[key])==r[key] for key in ("rows","real_rows","pad_rows")),k
        if k[0] in (0,24):
            assert max(r["base_real"],r["trial_real"],r["pair_real"])==0,k
        assert r["fallback_bands"]==0,k
        hit=json.loads(r["r8_paths"])
        assert not any("fallback" in h for h in hit),k
        if trial.get("CP8_R8_PROJECTIONS")=="v2" and r["rows"]<=16:
            assert hit.get("front_graph")==hit.get("joint_oa")==hit.get("joint_ob")==72,(k,hit)
        if trial.get("CP8_R8_PAD")=="1" and r["rows"]<=16 and k[0]!=24:
            assert hit.get("mask_padding")==72,(k,hit)
        if trial.get("CP8_R8_CPG")=="1" and k[0]==24 and r["rows"]==16:
            assert hit.get("short_gather")==72,(k,hit)
        if trial.get("CP8_R8_SAMPLE") and k[0]==2 and k[1] in LARGE:
            assert sum(n for name,n in hit.items() if name.startswith("sample_"))==72,(k,hit)
            if trial.get("CP8_R8_POSTPONE")=="1":
                assert hit.get("postpone")==hit.get("postpone_remap")==hit.get("postpone_consume")==72,(k,hit)
                assert not hit.get("postpone_dense"),(k,hit)
            if trial.get("CP8_R8_HANDOFF")=="1" and k[1]>131072:
                assert hit.get("native_handoff")==72,(k,hit)
            if trial["CP8_R8_SAMPLE"]=="tight":
                rank="56" if k[1]<=131072 else "36" if k[1]<=262144 else "24"
                assert hit.get("sample_"+rank)==hit.get("live"+rank)==72,(k,hit)
            if trial.get("CP8_R8_WIDE_CP")=="1":
                assert hit.get("wide_gather")==72,(k,hit)
            if trial.get("CP8_R8_RESTORE")=="twin":
                assert hit.get("spread_twin")==72,(k,hit)
            if trial.get("CP8_R8_META")=="1":
                assert hit.get("compact_meta")==72,(k,hit)
            if trial.get("CP8_R8_MAP")=="1":
                assert hit.get("direct_page")==72,(k,hit)
            if trial.get("CP8_R8_READ")=="1":
                assert hit.get("read_both")==hit.get("direct_sample")==72,(k,hit)
            if trial.get("CP8_R8_DELAY") in ("extra","both"):
                assert hit.get("delayed_kv")==72 and not hit.get("delayed_miss"),(k,hit)
                if trial.get("CP8_R8_CHUNK"):
                    assert hit.get("chunk_"+trial["CP8_R8_CHUNK"])==72,(k,hit)
                if trial.get("CP8_R8_WAIT")=="late":
                    assert hit.get("late_join")==72,(k,hit)
                if trial.get("CP8_R8_BODY")=="1" and k[1]>131072:
                    assert hit.get("prefix_cta")==72,(k,hit)
                if trial.get("CP8_R8_BODY")=="long":
                    assert hit.get("prefix_cta",0)==(72 if k[1]>262144 else 0),(k,hit)
            if trial.get("CP8_R8_SUBSET")=="1" and hit.get("medium_band"):
                need=sum(n for name,n in hit.items() if name.startswith("repair_"))
                assert hit.get("native_repair",0)==need,(k,hit)
            if trial.get("CP8_R8_REPAIR")=="1" and hit.get("joined_band"):
                need=sum(n for name,n in hit.items() if name.startswith("repair_"))
                assert hit.get("fused_repair",0)==need,(k,hit)
        if trial.get("CP8_R8_LT") and r["rows"]>=int(trial["CP8_R8_LT"]):
            assert hit.get("lt_qb")==72,(k,hit)
        if trial.get("CP8_R8_POSTPONE")=="1" and not trial.get("CP8_R8_LT") and r["rows"]>=3072:
            assert hit.get("cached_qb")==72 and not hit.get("lt_qb"),(k,hit)
        if trial.get("CP8_R8_STABLE")=="1" and k[0] in (2,3) and r["rows"]>=512:
            assert hit.get("stable_csa")==72,(k,hit)
    assert sum(x["real_rows"] for x in rows)==852366
    assert sum(x["pad_rows"] for x in rows)==514


def main():
    if not __debug__:
        raise RuntimeError("Validation requires Python assertions")
    p=argparse.ArgumentParser()
    p.add_argument("jobs",nargs="+",type=int)
    p.add_argument("--mode",choices=("warm","clean","baseline"))
    p.add_argument("--save",type=Path)
    p.add_argument("--verify",type=Path)
    a=p.parse_args()
    folders=[Path("../replay-results")/f"fusion-{j}" for j in a.jobs]
    rows=read(folders,False)
    assert len({r["r8_options"] for r in rows})==1
    for name,items in groups(rows):
        aggregate(name,items)
    hits=Counter()
    for r in rows:
        hits.update(json.loads(r["r8_paths"]))
    print("R8 paths",dict(hits))
    print("arena, peaks, incremental MiB",*[round(max(r[k] for r in rows)/1048576,2)
          for k in ("workspace_bytes","base_peak_bytes","trial_peak_bytes",
                    "base_increment_bytes","trial_increment_bytes")])
    if a.mode:
        verify(folders,rows,a.mode)
    if a.save:
        with a.save.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    if a.verify:
        with a.verify.open() as f:
            prior=list(csv.DictReader(f))
        assert prior==[{k:str(v) if v is not None else "" for k,v in r.items()} for r in rows]
        print("reproduced",a.verify)


if __name__=="__main__":
    main()

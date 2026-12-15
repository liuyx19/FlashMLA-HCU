"""Summarize non-additive, nested calls from measurement-only GPU/CPU markers."""
import csv
import json
import sys
from pathlib import Path
from collections import defaultdict
from statistics import median

from edges import segments

stages={
    "chain":"total", "prepare":"_forward_prepare", "WqA_KV":"linear5120",
    "WqB":"Q","C2_store":"_low_ratio_write_group",
    "Indexer":"_low_ratio_index_topk_dense", "key_load":"get_low_ratio_index_k_fp4",
    "score_select":"select", "tie_replay":"repair_rows", "SWA_launch":"prefetch_swa_layer",
    "SWA_wait":"wait_swa_prefetch","extra_launch":"maybe_prefetch_cp_kv_extra",
    "attention":"attention","FlashMLA":"FlashMLA","WoA":"WoA","WoB":"WoB",
}


def summarize(job):
    folder=Path(f"../replay-results/fusion-{job}")
    assert (folder/"summary.json").exists()
    for rank0 in sorted(folder.glob("*--rank0.json")):
        data=defaultdict(lambda:defaultdict(list))
        for rk in range(8):
            f=rank0.with_name(rank0.name.replace("rank0.",f"rank{rk}."))
            raw=json.loads(f.read_bytes())
            assert raw["rank"]==rk
            for arm in (raw["records"],raw["candidates"]["r8"]):
                for row in arm:
                    if row["warm"]:
                        continue
                    assert row["finite"]
                    obs=data[row["variant"]]
                    spans=defaultdict(list)
                    for name,depth,at,gpu,host_at,host,*_ in segments(row):
                        spans[name].append((gpu,host))
                    for key,name in stages.items():
                        if name in spans:
                            obs[key].append(tuple(sum(v) for v in zip(*spans[name])))
        for version,values in data.items():
            total=len(values["chain"])
            assert total==32,(rank0,version,total)
            entry=dict(job=job,case=raw["case"],variant=version,count=total)
            for k in stages:
                pairs=values[k]
                entry[k+"_n"]=len(pairs)
                for j,suffix in enumerate(("_gpu","_host")):
                    entry[k+suffix]=round(median(p[j] for p in pairs),5) if pairs else None
            yield entry


if __name__=="__main__":
    rows=list(summarize(sys.argv[1]))
    with Path(sys.argv[2]).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for row in rows:
        print(row["case"],row["variant"]," ".join(
            f"{row[k+'_gpu']:.3f}" if row[k+"_n"] else "." for k in stages))

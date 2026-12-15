"""Aggregate diagnostic KV stores, remapping inputs and physical page reads."""
import csv
import json
from pathlib import Path
import sys


def collect(folder, pattern="*-rank0.kv"):
    for p in sorted(folder.glob(pattern)):
        rows = [json.loads(p.with_name(p.name.replace("rank0.",f"rank{rank}.")).read_text())
                for rank in range(8)]
        result = dict(job=folder.name, scope=p.name[:-9])
        for fn,key in (("_low_ratio_write_group","store"),("remap_extra_indices_for_read","remap"),
                       ("selection","page")):
            matches = [[x for x in row if x["fn"]==fn and
                        (fn!="selection" or x["parameter"]=="c2_sparse_page_indices")]
                       for row in rows]
            if (fn=="_low_ratio_write_group" and not any(matches) and
                    all(any(x["fn"]=="prefetch_low_ratio_extra_layer" for x in row) for row in rows)):
                for suffix in ("_min","_rank0_zeros","_first128_total"):
                    result[key+suffix]=None
                continue
            assert all(len(m)==1 for m in matches),(p,fn,list(map(len,matches)))
            data = [m[0] for m in matches]
            result[key+"_min"] = min((x["minimum"] for x in data if x["minimum"] is not None), default=None)
            result[key+"_rank0_zeros"] = data[0]["zeros"]
            result[key+"_first128_total"] = sum(x["first_page"] for x in data)
        yield result


if __name__=="__main__":
    data=list(collect(Path(sys.argv[1]), *sys.argv[3:]))
    with Path(sys.argv[2]).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=data[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)

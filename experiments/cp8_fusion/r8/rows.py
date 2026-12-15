"""Rows changed vs the first invocation per rank, including untimed diagnostics."""
import json
import sys
import csv
from pathlib import Path
from collections import Counter


def inspect(folder):
    assert (folder/"summary.json").exists()
    for p in sorted(folder.glob("*--rank0.json")):
        groups={}
        for rank in range(8):
            data=json.loads(p.with_name(p.name.replace("rank0.",f"rank{rank}.")).read_text())
            for records in [data["records"],data["candidates"]["r8"]]:
                for rec in records:
                    assert rec["finite"]
                    tail=rec["tail"]
                    n=rec["real_rows"]
                    for group,s in [("real",slice(None,n)),("pad",slice(n,None))]:
                        key=rec["variant"],group
                        st=groups.setdefault(key,Counter())
                        st["peak_abs"]=max(st["peak_abs"],rec["capture_"+group])
                        st["rows"]+=len(tail["output"][s])
                        st["repeated_attention"]+=sum(tail["same_rows"][s])
                        for what in ("query","ids","kv","attention","lse","output"):
                            st[what]+=sum(int(x!=0) for x in tail[what][s])
        for (v,g),stats in sorted(groups.items()):
            yield dict(job=folder.name,case=p.name.split("--rank")[0],variant=v,group=g,**stats)


if __name__=="__main__":
    rows=list(inspect(Path(sys.argv[1])))
    assert rows
    with Path(sys.argv[2]).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

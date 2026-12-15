"""Inspect the exact per-row metadata delivered to FlashMLA for the short tail."""
import csv
from collections import Counter
from pathlib import Path
import json
import sys


def inspect(folder):
    assert (folder/"summary.json").exists()
    cases=sorted(folder.glob("*--rank*.json"))
    for path in cases:
        item=json.loads(path.read_bytes())
        for label,seq in (("r7",item["records"]),("r8",item["candidates"]["r8"])):
            values=Counter()
            capture={}
            for rec in seq:
                pad=rec["r8_pad"]
                real=rec["real_rows"]
                assert rec["variant"]==label and rec["finite"]
                assert real==pad["real"][0]
                for row in range(real,pad["nrows"]):
                    def entry(key):
                        v=pad[key]
                        return (v[row][0] if isinstance(v[row],list) else v[row]) if v is not None else None
                    key=(row,*[entry(k) for k in ("core","pos","swa_lens","swa_ids","raw","lens","idx")])
                    values[key]+=1
                    capture[key]=max(capture.get(key,0),rec["capture_pad"])
            for key,n in values.items():
                yield dict(case=item["case"],rank=item["rank"],version=label,
                           **dict(zip(("row","core","pos","swa_length","swa_first","raw_length",
                                       "length","first"),key)),calls=n,call_pad_max=capture[key])


if __name__=="__main__":
    rows=list(inspect(Path("../replay-results")/f"fusion-{sys.argv[1]}"))
    with Path(sys.argv[2]).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for case in sorted({r["case"] for r in rows}):
        for version in ("r7","r8"):
            group=[r for r in rows if r["case"]==case and r["version"]==version]
            levels=Counter()
            for row in group:
                levels[tuple(row[k] for k in ("pos","swa_length","length","first"))]+=row["calls"]
            print(case,version,sum(levels.values()),levels.most_common(6))

"""Summarize real-operand R7 screening logs, keeping all failures visible."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import argparse
import csv
import re

record = re.compile(r"\b(R7[PS]) (\d+) (\d+) (\w+) (\w+) (\d+) ([\d.eE+-]+) ([\d.eE+-]+)")


def results(paths):
    for path in paths:
        groups=defaultdict(dict)
        for match in record.finditer(path.read_text(errors="replace")):
            tag,rank,m,shape,candidate,diff,base,ms=match.groups()
            key=(tag,int(m),shape,candidate)
            if int(rank) in groups[key]:
                raise ValueError(("duplicate rank",path,key,rank))
            groups[key][int(rank)]=(int(diff),float(base),float(ms))
        if not groups:
            raise ValueError(("missing measurements",path))
        for (tag,m,shape,candidate),rows in sorted(groups.items()):
            unequal,baseline,trial=zip(*rows.values())
            valid=set(rows)==set(range(8)) and not sum(unequal) and min(baseline+trial)>0
            yield dict(job=path.stem,kind=tag,rows=m,shape=shape,candidate=candidate,
                       ranks=len(rows),different=sum(unequal),valid=int(valid),
                       base_ms=round(median(baseline),6),trial_ms=round(median(trial),6),
                       base_max=round(max(baseline),6),trial_max=round(max(trial),6),
                       saved_pct=round(100*(1-median(trial)/median(baseline)),3))


def projection(paths):
    for path in paths:
        for line in path.read_text().splitlines():
            if line.startswith("MMPAIR "):
                _,m,op,lib,cfg,diff,nonrot,b,c,pct=line.split()
                yield dict(job=path.stem,rows=int(m),projection=op,library=lib,config=int(cfg),
                           different=int(diff),outside_tail64=int(nonrot),base_ms=float(b),
                           trial_ms=float(c),saved_pct=float(pct))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("paths",nargs="+",type=Path)
    parser.add_argument("--csv",type=Path)
    parser.add_argument("--projection",action="store_true")
    opts=parser.parse_args()
    rows=list((projection if opts.projection else results)(opts.paths))
    if opts.csv:
        with opts.csv.open("w",newline="") as out:
            writer=csv.DictWriter(out,rows[0].keys(),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    if opts.projection:
        print(len(rows),"configurations,",sum(r["different"] for r in rows),"different elements")
        raise SystemExit()
    for r in rows:
        print(r["job"],r["rows"],r["shape"],r["candidate"],r["different"],r["valid"],
              r["base_ms"],r["trial_ms"],r["saved_pct"])

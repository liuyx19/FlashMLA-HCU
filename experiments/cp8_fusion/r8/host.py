"""Aggregate self times by source and attach the largest caller for each function."""
from collections import Counter,defaultdict
import csv
from pathlib import Path
import pstats
import re
from statistics import median
import sys


def site(where):
    path,line,name=where
    name=re.sub(r" at 0x[0-9a-f]+","",name)
    return f"{Path(path).name}:{line} {name}"


def summary(job):
    by_case=defaultdict(list)
    for f in (Path("../replay-results")/f"fusion-{job}").glob("*-rank*.prof"):
        by_case[f.stem.rsplit("-rank",1)[0]].append(f)
    assert by_case
    for case,files in sorted(by_case.items()):
        assert len(files)==8
        elapsed,called,total=defaultdict(Counter),defaultdict(Counter),defaultdict(Counter)
        roots=defaultdict(Counter)
        for rank,filename in enumerate(sorted(files)):
            stats=pstats.Stats(str(filename))
            for loc,(_,n,tt,ct,callers) in stats.stats.items():
                key=site(loc)
                elapsed[key][rank]+=tt*1e6
                total[key][rank]+=ct*1e6
                called[key][rank]+=n
                for func,v in callers.items():
                    roots[key][site(func)]+=v[2]
        def ranks(d):
            return [d[r] for r in range(8)]
        for key,values in sorted(elapsed.items(),key=lambda item:-median(ranks(item[1])))[:30]:
            caller=roots[key].most_common(1)
            yield dict(job=job,case=case,site=key,ranks=len(values),calls=median(ranks(called[key])),
                       self_median_us=round(median(ranks(values)),3),self_max_us=round(max(values.values()),3),
                       inclusive_median_us=round(median(ranks(total[key])),3),caller=caller[0][0] if caller else "")


if __name__=="__main__":
    job,label=sys.argv[1:]
    rows=list(summary(job))
    for r in rows[::30]:
        print(r["case"],r["site"],r["self_median_us"],r["self_max_us"])
    with Path(f"docs/results/cp8-r8-{label}-host.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

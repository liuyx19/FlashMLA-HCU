"""Profile slow host dispatch functions; elapsed times include instrumentation."""
import pstats
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

groups = defaultdict(list)
for path in Path(sys.argv[1]).glob("*.prof"):
    groups[path.stem.rsplit("-rank",1)[0]].append(path)
for key,files in sorted(groups.items()):
    totals = defaultdict(list)
    for path in files:
        for (file,line,name),(cc,n,tt,ct,callers) in pstats.Stats(str(path)).stats.items():
            totals[(Path(file).name,line,name)].append(tt*1e3)
    print(key,len(files))
    for loc,values in sorted(totals.items(),key=lambda kv:-median(kv[1]))[:15]:
        print("%6.3f %d" % (median(values),len(values)),*loc)

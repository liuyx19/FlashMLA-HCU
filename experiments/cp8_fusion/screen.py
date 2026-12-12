"""Read rank-tagged, interleaved screen logs. Omit broken records, keep counts."""
import re
import csv
from pathlib import Path
from collections import defaultdict
from statistics import median

configs = {
    1409375: ('R3MM',r'(\d+) (\d+) (\d+) (-?\d+) (\d+) ([0-9]+\.[0-9]+)'),
    1409396: ('R2Q',r'(\d+) (\d+) ()(\w+) (\d+) [^ ]+ ([0-9]+\.[0-9]+)'),
    1409410: ('R2OUT',r'(\d+) (\d+) (\d+) (\w+) \[(\d+, \d+)\] ([0-9]+\.[0-9]+)'),
}
configs[1409411] = configs[1409410]
configs[1409498] = configs[1409375]
with open("docs/results/cp8-r3-screen.csv","w",newline='') as handle:
    writer = csv.writer(handle,lineterminator='\n')
    writer.writerow(('job','rows','k_or_bucket','config','ranks','unequal','median_ms'))
    for job,(key,pattern) in configs.items():
        data=defaultdict(dict)
        text=Path(f"build/cp8-{job}.log").read_text(errors='replace')
        for rank,t,k,conf,diff,ms in re.findall(key+' '+pattern,text):
            data[(int(t),k,conf)][rank]=(sum(map(int,diff.split(', '))),float(ms))
        for (t,k,conf),r in sorted(data.items()):
            writer.writerow((job,t,k,conf,len(r),sum(v[0] for v in r.values()),round(median(v[1] for v in r.values()),6)))

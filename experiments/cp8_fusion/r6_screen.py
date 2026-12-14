"""Aggregate split stdout lines from the eight ranks."""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(log):
    grouped = defaultdict(dict)
    pattern = r'R6MM ([0-7]) (\d+) (\w+) (\w+) (\d+) ([0-9.]+)'
    for rank, t, op, key, diff, ms in re.findall(pattern,log.read_text()):
        values = grouped[int(t),op,key]
        assert rank not in values
        values[rank] = int(diff),float(ms)
    for (t,op,key), values in sorted(grouped.items()):
        yield (log.stem,t,op,key,len(values),sum(d for d,_ in values.values()),
               round(median(ms for _,ms in values.values()),7))


if __name__ == '__main__':
    with Path(sys.argv[1]).open('w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['job','t','projection','candidate','ranks','unequal','ms'])
        for filename in sys.argv[2:]:
            out.writerows(summarize(Path(filename)))

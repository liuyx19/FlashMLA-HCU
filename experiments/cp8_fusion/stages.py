"""Profile maxima across ranks. Nested stream intervals must not be summed."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def gather(root):
    records = defaultdict(lambda: defaultdict(list))
    for path in sorted(root.glob('*--rank*.json')):
        data = json.loads(path.read_text())
        for r in data["records"]:
            if r["warm"]:
                continue
            key = data["case"],r["iteration"]
            records[key]['chain'].append(r['gpu_event_ms'])
            for tag,duration,stream in r['stages']:
                records[key][tag].append(duration)
    grouped = defaultdict(lambda: defaultdict(list))
    for (case,i),values in records.items():
        assert len(values['chain']) == 8
        for tag,xs in values.items():
            grouped[case][tag].append(max(xs))
    return [{**{'case':case},**{k:round(median(v),5) for k,v in values.items()}}
            for case,values in grouped.items()]


if __name__ == '__main__':
    rows=gather(Path(sys.argv[1]))
    if rows:
        with open(sys.argv[2],'w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        for row in rows:
            print(row)

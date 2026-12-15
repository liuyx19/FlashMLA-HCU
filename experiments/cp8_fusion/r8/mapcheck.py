"""Validate the eight individual staging checks per request shape."""
import csv
import json
import re
import sys
from pathlib import Path


job=sys.argv[1]
assert (Path("../replay-results")/f"fusion-{job}/summary.json").exists()
records=[]
for m in re.finditer(r'R8_MAP_LAYOUT (\{[^{}]*?\})',Path(f"build/cp8-{job}.log").read_text()):
    records.append(dict(job=job,**json.loads(m[1])))
records.sort(key=lambda r:(r["n"],r["rank"]))
assert len({(r["n"],r["rank"]) for r in records})==len(records)
for n in sorted({r["n"] for r in records}):
    group=[r for r in records if r["n"]==n]
    assert {r["rank"] for r in group}==set(range(8)),n
    print(n,len(group),sum(r["identity"] for r in group),sum(r["reused"] for r in group))
assert len(records)==40
with Path(sys.argv[2]).open("w",newline="") as f:
    out=csv.DictWriter(f,fieldnames=records[0],lineterminator="\n")
    out.writeheader()
    out.writerows(records)

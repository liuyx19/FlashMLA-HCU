"""Inspect every available persistent tensor check without printing KV data."""
from pathlib import Path
import json
import sys
from collections import Counter

totals=Counter()
errors=Counter()
for folder in map(Path,sys.argv[1:]):
    for file in sorted(folder.glob("*--rank*.json")):
        data=json.loads(file.read_bytes())
        for rows in [data["records"],*data.get("candidates",{}).values()]:
            for row in rows:
                if "persistent_state" not in row:
                    continue
                version=row["variant"]
                totals[version]+=1
                state=row["persistent_state"]
                if not state["passed"]:
                    errors[version]+=1
                    print(folder.name,data["case"],data["rank"],version,row["iteration"],
                          json.dumps(state["failures"],separators=(",",":")))
assert totals
for version,count in totals.items():
    print(version,"failed",errors[version],"of",count)

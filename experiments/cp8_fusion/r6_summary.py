"""Aggregate complete CP8 comparisons, retaining unchanged rows as controls."""
import csv
import sys
from pathlib import Path


def report(path):
    with path.open() as f:
        data = list(csv.DictReader(f))
    with path.with_name("cp8-r5-final.csv").open() as f:
        expected = list(csv.DictReader(f))
    def signature(rows):
        return sorted((r["length"], r["layer"], r["rows"]) for r in rows)
    assert len(data) == 64 and signature(data) == signature(expected)
    assert all(r["parent"] == "r5" and int(r["repeats"]) == 9 for r in data)
    print(path.name)
    for lo,hi in ((1,4096),(1,16),(512,1025),(1,1025),(2048,4096)):
        sub = [r for r in data if lo <= int(r["rows"]) <= hi]
        def total(key):
            return sum(float(r[key]) for r in sub)
        a,b = total("base_ms"),total("optimized_ms")
        print(lo,hi,len(sub),round(a,3),round(b,3),round(100*(1-b/a),2),
              sum(float(r["saved_pct"])>0 for r in sub),int(total("faster_iterations")))
    print("wall ms",round(total_all(data,"base_wall_ms"),3),round(total_all(data,"optimized_wall_ms"),3))
    print("max vs capture",*[max(float(r[key]) for r in data)
          for key in ("base_capture_max","optimized_capture_max")])
    for r in data:
        if int(r["base_state_fail"])+int(r["optimized_state_fail"]):
            print("state",r["length"],r["layer"],r["base_state_fail"],r["optimized_state_fail"])


def total_all(data,key):
    return sum(float(r[key]) for r in data)


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        report(Path(filename))

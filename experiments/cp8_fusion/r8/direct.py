"""Within-round comparisons for the isolated three-arm large-Q diagnostic."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import sys


ROUTES = ("r8_lt", "r8_triton", "r8_graph")


def collect(job):
    root = Path("../replay-results") / f"fusion-{job}"
    cases = defaultdict(dict)
    for p in root.glob("*--rank*.json"):
        x = json.loads(p.read_bytes())
        assert x["r8_options"]["CP8_R8_DIRECT"] == "qb"
        assert x["r7_options"].get("CP8_R7_KEEP_CACHE") == "1"
        key = x["case"]
        rank = x["rank"]
        assert rank not in cases[key]
        cases[key][rank] = {ROUTES[0]: x["records"], **x["candidates"]}
    assert cases
    for key, ranks in sorted(cases.items()):
        assert set(ranks) == set(range(8))
        assert all(set(d) == set(ROUTES) for d in ranks.values())
        row = dict(job=job, case=key, T=ranks[0][ROUTES[0]][0]["shape"][0])
        for route_id, route in enumerate(ROUTES):
            records = [d[route] for d in ranks.values()]
            assert len(set(map(len, records))) == 1
            times = []
            errors = []
            slots = Counter()
            for i, group in enumerate(zip(*records)):
                warm = i < len(records[0])-9
                for r in group:
                    assert r["variant"] == route and r["iteration"] == i and r["warm"] == warm
                    assert r["finite"] and r["shape"] == [row["T"], 5120]
                    assert r["slot"] == (route_id-i)%3
                    hits = r["r8_hits"]
                    assert hits.count("lt_graph") == (route == "r8_graph")
                    # The audit repeats Q on the default stream without a graph.
                    expected = 2 if i == 0 else 1
                    assert hits.count("cached_qb") == expected * (route == "r8_triton")
                    assert hits.count("lt_qb") == expected * (route != "r8_triton")
                    assert not any("fallback" in h for h in hits)
                    if i in (0, len(records[0])-1):
                        assert r["persistent_state"]["passed"]
                    errors.append(r["capture_real"])
                if not warm:
                    times.append(max(x["gpu_event_ms"] for x in group))
                    slots[group[0]["slot"]] += 1
            assert slots == {0:3, 1:3, 2:3} and min(times)>0
            row[route+"_ms"] = median(times)
            row[route+"_peak"] = max(errors)
            row[route+"_times"] = json.dumps(times)
        yield row


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Validation requires assertions")
    rows = list(collect(sys.argv[1]))
    for layer in (None, 0, 2, 3):
        part = [r for r in rows if layer is None or r["case"].endswith(f"/layer{layer}")]
        print(layer, len(part), *(round(sum(r[v+"_ms"] for r in part), 4) for v in ROUTES))
    if len(sys.argv)>2:
        assert len(rows) == 11
        with Path(sys.argv[2]).open("w", newline="") as f:
            out = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            out.writeheader()
            out.writerows(rows)

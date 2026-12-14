"""Inspect CP8 per-stream GPU events. Nested stages must not be added."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


def stages(folder):
    for file in sorted(folder.glob("*--rank0.json")):
        data = [json.loads(file.with_name(file.name.replace("rank0.", f"rank{i}.")).read_text())
                for i in range(8)]
        rows = [[r for r in rank["records"] if not r["warm"]] for rank in data]
        assert all(rows) and len(set(map(len, rows))) == 1
        names = {k for row in rows for r in row for k, ms, stream in r["stages"]}
        for name in ["chain", *sorted(names)]:
            times = []
            calls = []
            for it in zip(*rows):
                assert len({r["iteration"] for r in it}) == 1
                series = [[r["gpu_event_ms"]] if name == "chain" else
                          [ms for k, ms, stream in r["stages"] if k == name] for r in it]
                calls.extend(map(len, series))
                times.append(max(map(sum, series)))
            yield dict(job=folder.name, case=data[0]["case"], stage=name, n=len(times),
                       min_calls=min(calls), max_calls=max(calls),
                       ms=round(median(times), 6))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--csv", type=Path)
    args = ap.parse_args()
    data = list(stages(args.folder))
    for case in sorted({r["case"] for r in data}):
        print(case, {r["stage"]:round(r["ms"], 3) for r in data if r["case"] == case})
    if args.csv and data:
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, data[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)

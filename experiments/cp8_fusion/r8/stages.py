"""Inclusive GPU event durations on the slowest rank per iteration."""
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median
import sys


def slow(folder, first):
    ranks = [json.loads((folder / first.name.replace("rank0.", f"rank{i}.")).read_bytes())
             for i in range(8)]
    histories = [[r for r in d["records"] if not r["warm"]] for d in ranks]
    assert len(set(map(len, histories))) == 1
    stats = []
    for sample in zip(*histories):
        row = max(sample, key=lambda r: r["gpu_event_ms"])
        times = Counter()
        for stage, ms, stream in row["stages"]:
            name = stage.replace("maybe_prefetch_cp_kv_", "prefetch_")
            if name.startswith("linear("):
                name = name.split(", ")[1].strip(")")
            times[name] += ms
        times["total"] = row["gpu_event_ms"]
        stats.append(times)
    return {"case": ranks[0]["case"], **{k: round(median(t[k] for t in stats), 5)
            for k in sorted(set().union(*stats))}}


if __name__ == "__main__":
    folder = Path("../replay-results") / ("fusion-" + sys.argv[1])
    data = [slow(folder, p) for p in sorted(folder.glob("*--rank0.json"))
            if len(list(folder.glob(p.name.replace("rank0.", "rank*.")))) == 8]
    if not data:
        sys.exit("No complete profiles")
    fields = ["case", "total"] + sorted(set().union(*data) - {"case","total"})
    output = Path(sys.argv[2]).open("w") if len(sys.argv)>2 else sys.stdout
    writer = csv.DictWriter(output, fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    if output is not sys.stdout:
        output.close()

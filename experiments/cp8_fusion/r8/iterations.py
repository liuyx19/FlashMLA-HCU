"""Portable timing pairs. No replay tensors or snapshot contents are copied."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


def timings(pair):
    root = Path("../replay-results") / pair["job"]
    pattern = f"length-{pair['length']}-v6--layer{pair['layer']}--rank"
    data = [json.loads((root / f"{pattern}{i}.json").read_bytes()) for i in range(8)]
    assert [x["rank"] for x in data] == list(range(8))
    base = [x["records"] for x in data]
    trial = [x["candidates"]["r8"] for x in data]
    assert len(set(map(len, base + trial))) == 1
    measured = []
    for i, samples in enumerate(zip(*(base + trial))):
        assert {x["iteration"] for x in samples} == {i}
        assert len({x["warm"] for x in samples}) == 1
        if samples[0]["warm"]:
            continue
        row = dict(job=pair["job"], length=pair["length"], layer=pair["layer"],
                   T=pair["rows"], iteration=i, parent=pair["parent"],
                   first=pair["parent"] if i % 2 == 0 else "r8")
        for group, label in enumerate(("base", "optimized")):
            block = samples[group*8:(group+1)*8]
            assert {r["slot"] for r in block} == {(i + group) % 2}
            for field, suffix in (("gpu_event_ms", ""), ("wall_ms", "_wall")):
                rank = max(range(8), key=lambda j: block[j][field])
                row[label + suffix + "_ms"] = block[rank][field]
                row[label + suffix + "_rank"] = rank
        measured.append(row)
    assert len(measured) == int(pair["repeats"]) == 9
    for key in ("base_ms", "optimized_ms", "base_wall_ms", "optimized_wall_ms"):
        assert median(x[key] for x in measured) == float(pair[key]), (key, pair["job"])
    return measured


def export(paths, dest):
    output = []
    for path in paths:
        with path.open() as fp:
            rows = list(csv.DictReader(fp))
        assert len(rows) == len({(r["length"], r["layer"]) for r in rows}) == 64
        for pair in rows:
            for record in timings(pair):
                output.append(dict(test=path.stem, **record))
    assert len({(r["job"], r["length"], r["layer"], r["iteration"])
                for r in output}) == len(output)
    with dest.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=output[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
    print(len(output), "paired iterations and all four medians verified")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Validation requires assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("pairs", nargs="+", type=Path)
    parser.add_argument("--save", type=Path, required=True)
    args = parser.parse_args()
    export(args.pairs, args.save)

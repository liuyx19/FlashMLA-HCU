"""Compare both versions to the same snapshot in the six short-tail replays."""
import argparse
import csv
import json
import math
from pathlib import Path


def ranks(folder):
    for length in (32769, 65539, 262147):
        for layer in (2, 3):
            case = f"length-{length}-v6"
            for rank in range(8):
                path = folder / f"{case}--layer{layer}--rank{rank}.json"
                data = json.loads(path.read_bytes())
                assert data["case"] == f"{case}/layer{layer}" and data["rank"] == rank
                base, trial = data["records"], data["candidates"]["r8"]
                assert len(base) == len(trial) == 28
                for i, (a, b) in enumerate(zip(base, trial)):
                    assert (a["variant"], b["variant"]) == ("r7", "r8")
                    assert a["iteration"] == b["iteration"] == i
                    assert a["warm"] == b["warm"] == (i < 4)
                    assert a["slot"] == i % 2 and b["slot"] == 1 - i % 2
                    assert a["real_rows"] == b["real_rows"] == length % 8
                    for row in (a, b):
                        assert row["finite"] and row["shape"] == [8, 5120]
                        assert max(row["capture_real"], row["capture_pad"]) == row["max_abs"]
                        if i in (0, 27):
                            assert row["persistent_state"]["passed"]
                for phase, part in (("warm", slice(4)), ("timed", slice(4, None))):
                    for area in ("real", "pad"):
                        x, y = ([r["capture_" + area] for r in rows[part]]
                                for rows in (base, trial))
                        assert all(math.isfinite(v) and v >= 0 for v in x + y)
                        yield dict(job=folder.name, length=length, layer=layer, rank=rank,
                                   phase=phase, area=area, pairs=len(x),
                                   ref_nonzero=sum(v > 0 for v in x), ref_max=max(x),
                                   opt_nonzero=sum(v > 0 for v in y), opt_max=max(y),
                                   higher=sum(b > a for a, b in zip(x, y)),
                                   lower=sum(b < a for a, b in zip(x, y)))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python with assertions enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("save", type=Path)
    args = parser.parse_args()
    rows = list(ranks(args.folder))
    with args.save.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    for phase in ("warm", "timed"):
        for area in ("real", "pad"):
            group = [r for r in rows if r["phase"] == phase and r["area"] == area]
            print(phase, area, {k: sum(r[k] for r in group)
                  for k in ("pairs", "ref_nonzero", "opt_nonzero", "higher", "lower")})

"""Verify the forced rejection experiment from rejectg.patch. Ignore timings."""
import argparse
import csv
import json
from pathlib import Path

from accept import LARGE


def check(folder):
    assert (folder / "summary.json").exists()
    assert len(list(folder.glob("*--rank*.json"))) == len(LARGE) * 8
    stages = ("postpone", "batch_fallback", "postpone_dense", "dense_exact",
              "postpone_remap", "postpone_consume")
    for n in sorted(LARGE):
        for rank in range(8):
            stem = f"length-{n}-v6"
            data = json.loads((folder / f"{stem}--layer2--rank{rank}.json").read_bytes())
            assert data["rank"] == rank and data["case"] == stem + "/layer2"
            records = data["candidates"]["r8"]
            assert len(records) == len(data["records"]) == 2
            for i, (ref, item) in enumerate(zip(data["records"], records)):
                assert (ref["variant"], item["variant"]) == ("r7", "r8")
                for x in (ref, item):
                    assert x["iteration"] == i and x["warm"] == (i == 0)
                    assert x["finite"] and x["persistent_state"]["passed"]
                hits = item["r8_hits"]
                assert all(hits.count(stage) == 1 for stage in stages), hits
                order = [hits.index(stage) for stage in stages]
                assert sorted(order) == order
                normal, = [s for s in ("joined_band", "medium_band") if s in hits]
                assert order[0] < hits.index(normal) < order[1]
                yield dict(job=folder.name, length=n, rank=rank, iteration=i, normal=normal,
                           native_handoff=hits.count("native_handoff"),
                           exact=hits.count("dense_exact"), real_rows=item["real_rows"],
                           ref_real=ref["capture_real"], opt_real=item["capture_real"],
                           pair_real=max(ref["pair_real"], item["pair_real"]))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("save", type=Path)
    args = parser.parse_args()
    rows = list(check(args.folder))
    with args.save.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    print("exact", sum(r["exact"] for r in rows), "of", len(rows),
          "native", sum(r["native_handoff"] for r in rows),
          "max", *(max(r[k] for r in rows) for k in ("ref_real", "opt_real", "pair_real")))

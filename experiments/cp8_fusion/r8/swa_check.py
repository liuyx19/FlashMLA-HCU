"""Verify all stress markers against the diagnostic records, excluding times."""
import csv
import json
from pathlib import Path
import sys


def collect(job):
    root=Path(f"../replay-results/fusion-{job}")
    log=Path(f"build/cp8-{job}.log").read_text()
    assert (root/"summary.json").is_file()
    assert "R7_STRESS_DIFF" not in log and "R7 SWA repeat" not in log
    records=[]
    for file in sorted(root.glob("*--rank*.json")):
        data=json.loads(file.read_bytes())
        assert data["r7_options"]["CP8_R7_STRESS_ALL"]=="1"
        assert data["r8_options"]["CP8_R8_TRACE"]=="stress"
        repeat=int(data["r7_options"]["CP8_R7_STRESS"])
        assert repeat==12 and data["case"].endswith("/layer0")
        for label,seq in (("r7",data["records"]),("r8",data["candidates"]["r8"])):
            assert all(x["variant"]==label and x["finite"] and x["source_flashmla_calls"]==1
                       and x["capture_real"]==x["pair_real"]==0 and x["real_rows"]==x["shape"][0]
                       and x.get("persistent_state",{}).get("passed",True)
                       for x in seq)
            records.append(dict(job=job,case=data["case"],rank=data["rank"],variant=label,
                                forwards=len(seq),repeats=repeat,checks=repeat*len(seq),
                                max_real=max(x["capture_real"] for x in seq)))
    assert len(records)==len({(r["case"],r["rank"],r["variant"]) for r in records})==48
    assert sum(r["forwards"] for r in records)==log.count("R7_STRESS")==240
    return records


if __name__=="__main__":
    rows=collect(int(sys.argv[1]))
    print(len(rows),sum(r["checks"] for r in rows))
    with Path(sys.argv[2]).open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

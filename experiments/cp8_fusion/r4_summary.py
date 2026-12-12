"""Validate coverage and report full and changed-path timings."""
import ast
import csv
from pathlib import Path
import re
from statistics import median
import sys

results = Path("docs/results")


def summarize(file):
    data = list(csv.DictReader(file.open()))
    assert len(data)==64
    for row in data:
        length,layer,rows = (int(row[k]) for k in ("length","layer","rows"))
        assert row["parent"]=="r3final" and row["candidate"]=="r4"
        assert int(row["packed"]) == int(layer==0 and rows>=512), row
        tiles = {524288:4,262144:2,260000:2}
        assert int(row["topk_hits"]) == (tiles.get(length,0) if layer==2 else 0), row
        assert int(row["pipe_tiles"])==0
        if int(row["base_state_fail"])+int(row["optimized_state_fail"]):
            print("persistent state failures",length,layer,row["base_state_fail"],row["optimized_state_fail"])
            assert int(row["packed"])+int(row["topk_hits"])==0, row
        if int(row["packed"]):
            assert row["pack_sha"] and not int(row["unequal_pairs"])
    for name,group in [
        ("all",data),("pack",[r for r in data if int(r["packed"])]),
        ("topk",[r for r in data if int(r["topk_hits"])]),
        ("changed",[r for r in data if int(r["packed"])+int(r["topk_hits"])]),
        ("unchanged",[r for r in data if not int(r["packed"])+int(r["topk_hits"])])]:
        b,c,bw,cw = (sum(float(r[k]) for r in group) for k in
                    ("base_ms","optimized_ms","base_wall_ms","optimized_wall_ms"))
        print(name,len(group),"wins",sum(float(r["saved_pct"])>0 for r in group),
              f"GPU {b:.3f} {c:.3f} {100*(1-c/b):.3f}% wall {bw:.3f} {cw:.3f} {100*(1-cw/bw):.3f}%")


def screen(log):
    groups = {}
    for payload in re.findall(r'R4TOP (\([^()\n]*\))',log.read_text()):
        rank,rows,width,threads,samples,diff,base,candidate = ast.literal_eval(payload)
        groups.setdefault((rows,width,threads,samples),{})[rank] = (diff,base,candidate)
    assert len(groups)==16
    with (results/"cp8-r4-screen.csv").open("w",newline="") as f:
        out=csv.writer(f,lineterminator="\n")
        out.writerow("rows,width,threads,samples,index_mismatches,base_ms,variant_ms".split(","))
        for key,ranks in sorted(groups.items()):
            assert set(ranks)==set(range(8))
            diff,b,c = zip(*ranks.values())
            out.writerow((*key,sum(diff),median(b),median(c)))


if __name__=="__main__":
    for path in map(Path,sys.argv[1:]):
        if path.suffix==".log":
            screen(path)
        else:
            summarize(path)

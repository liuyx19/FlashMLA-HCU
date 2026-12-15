"""Process a fixed-order rocprof capture and validate the 512 MiB copy probes."""
import csv
from pathlib import Path
import sys


def read(job,split=False):
    with (Path("build")/f"r8-pmc-{job}"/"measured.csv").open() as f:
        capture=list(csv.DictReader(f))
    tags=[("probe","copy16")]*2
    for variant in ("r7","r8"):
        ops=["prefix_score","prefix_bound","filter","select512","repair"]
        if variant=="r8" and split:
            ops[2:3]=["filter_first","filter_tail"]
        tags.extend((variant,name) for name in ops)
    tags.extend(("parent",name) for name in ("expand","grouped_mm","requant_bf16"))
    assert len(tags)==len(capture)
    for (version,name),row in zip(tags,capture):
        expect="bf16_fp4_persistent128" if name.startswith("filter") or name in ("prefix_score","repair") else name
        assert expect in row["KernelName"],row
        assert int(row["grd"])==int(float(row["Wavefronts"]))*int(row["wave_size"])
        if name=="copy16":
            assert all(abs(float(row[k])-524288)<64 for k in ("FetchSize","WriteSize"))
        # DTK's gfx936 L2CacheHit reports a fraction. Retain raw values.
        yield dict(job=job,version=version,op=name,dispatch=row["Index"],
                   **{k:row[k] for k in ("grd","wgr","lds","scr","arch_vgpr","sgpr","wave_size",
                                         "FetchSize","WriteSize","L2CacheHit","LDSBankConflict","Wavefronts")})


if __name__=="__main__":
    rows=list(read(sys.argv[1],"--split" in sys.argv[3:]))
    path=sys.argv[2] if len(sys.argv)>2 else "docs/results/cp8-r8-pmc.csv"
    with Path(path).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for version in ("r7","r8"):
        print(version,*[round(sum(float(r[key]) for r in rows if r["version"]==version)/1024,3)
                         for key in ("FetchSize","WriteSize")])

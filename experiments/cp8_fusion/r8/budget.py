"""One-device core work estimates. The byte counts are logical traversals, not HBM counters."""
import csv
from pathlib import Path


def estimates():
    with Path("docs/results/cp8-r8-roof.csv").open() as f:
        roof={r["kind"]:float(r["median_tera"])*1e9 for r in csv.DictReader(f)}
    def row(name,t,dtype,ops,volume,notes):
        c,b=ops/roof[dtype],volume/roof["copy"]
        return dict(stage=name,T=t,arithmetic=dtype,ops=ops,logical_bytes=volume,
                    compute_ms=c,bytes_ms=b,ideal_ms=max(c,b),note=notes)
    for t in (1,3,8,16,512,1024,2048,3828,3962,4096):
        for name,k,n,g in (("WqA+KV",5120,1792,1),("WqB",1280,32768,1),
                           ("WoA",4096,1024,8),("WoB",8192,5120,1),("IndexQ",1280,4096,1)):
            volume=g*(t*k+k*n+t*n*2+4*(t+n))
            yield row(name,t,"int8",2*t*k*n*g,volume,"int8 operand and weight, scale, bf16 store")
        for span in (128,640):
            # One unique cache window shared by all rows is an optimistic lower bound.
            yield row("Attn"+str(span),t,"bf16",4*t*64*512*span,
                      2*t*32768+2*512*span+4*t*span+t*32768+4*t*8,
                      "full slots; maximum K/V sharing; int8 epilogue; excludes softmax and conversion")
    for t,n,first in ((4096,32768,8192),(3962,65000,16384),(4096,65536,16384),
                      (3828,130000,16384),(4096,131072,16384),(4096,262144,16384)):
        work=2*t*n*32*128
        src=t*32*(128*2+4)+n*68
        yield row("IndexScore"+str(n),t,"bf16",work,src+4*t*n,
                  "unmasked rectangle; dense scores; excludes selection and traffic from reloads")
        cap=n//4 if n==32768 else n//8
        yield row("IndexBound"+str(n),t,"bf16",work,src+4*t*first+8*t*cap,
                  "unmasked rectangle; maximum candidate payload; excludes repair and reloads")


if __name__=="__main__":
    records=list(estimates())
    with Path("docs/results/cp8-r8-budget.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=records[0],lineterminator="\n")
        w.writeheader()
        w.writerows(records)

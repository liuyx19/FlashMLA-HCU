"""Screen prefix length and capacity on complete synthetic bands."""
from statistics import median
import random
import torch
from smoke import function,invoke
from test_compact import inputs,original,cp8_compact


def sweep(m,n,splits,mode):
    tensors=inputs(m,n)
    dense=torch.empty((m,n),device="cuda")
    selected=torch.empty((m,512),device="cuda",dtype=torch.int32)
    samples=8192 if n==262144 else 4096
    m19=function(f"../replay-bundle/repo/runtime/overlay-p/m19_topk_1024_{samples}.so","m8_launch",5,2)
    kernel="tails" if n==130000 else "rotcompact"
    compact=function(f"build/libr7_{kernel}.so","r7_compact",12,6)
    select=function("build/libr7_select.so","r7_track",5,2)

    def base():
        invoke(original,[*tensors,dense],[m,n,n,splits,mode])
        invoke(m19,[dense,tensors[-1],tensors[-2],selected,None],[m,n])

    base()
    gold=selected.sort(1).values
    cases={(0,0):base}
    for first in (8192,12288,16384,20480,24576,32768):
        for divisor in (8,16):
            cap=n//divisor
            def run(first=first,cap=cap):
                return cp8_compact.select(*tensors,original,compact,splits,mode,first,cap,
                                           selector=select,repair=m19)
            y,reason=run()
            if reason:
                print('DECLINE',m,n,first,cap,reason)
                continue
            assert torch.equal(y.sort(1).values,gold)
            cases[first,cap]=run
    starts=list(cases)
    timings={k:[] for k in starts}
    for i in range(13):
        random.shuffle(starts)
        for k in starts:
            a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            result=cases[k]()
            b.record()
            b.synchronize()
            if k!=(0,0):
                assert result[1]==0
            if i>=2:
                timings[k].append(a.elapsed_time(b))
    for (first,cap),ms in timings.items():
        print('BOUND',m,n,first,cap,round(median(ms),6))


if __name__=="__main__":
    torch.manual_seed(4242)
    random.seed(4242)
    for shape in [(1024,262144,8,1),(2048,131072,8,0),(1908,130000,8,0),(4096,65536,16,0)]:
        sweep(*shape)

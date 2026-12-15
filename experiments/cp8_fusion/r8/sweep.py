"""Tune the joined exact kernel on signed synthetic inputs, checking all top sets."""
from statistics import median
import random
import torch
from smoke import function,invoke
from test_compact import inputs,original,cp8_compact


def run(m,n):
    q,k,sf,w,lo,hi=inputs(m,n)
    w.normal_(0,0.014)
    tail=m%32 or n%128
    lib="build/libr8_refine_w"+("_tails" if tail else "")+".so"
    compact=function(lib,"r7_compact",12,6)
    select=function("build/libr7_select.so","r7_track",5,2)
    sz=8192 if n==262144 else 4096
    fix=function(f"../replay-bundle/repo/runtime/overlay-p/m19_topk_1024_{sz}.so","m8_launch",5,2)
    first=8192 if n==32768 else 16384
    divisor=4 if n==32768 else 8
    steps=32 if n==32768 else 16
    order=int(n in (262144,32768))
    data=q,k,sf,w,lo,hi
    dense=torch.empty((m,n),device=q.device)
    invoke(original,[*data,dense],[m,n,n,steps,order])
    gold=torch.empty((m,512),device=q.device,dtype=torch.int32)
    invoke(fix,[dense,hi,lo,gold,None],[m,n])
    gold=gold.sort(1).values
    del dense
    def packed(qp,kp,sp,wp,*args):
        wt=torch.nn.functional.pad(w,(0,0,0,-len(w)%32)) if tail else w
        wt=wt.view(-1,32,32).transpose(1,2).contiguous()
        return compact(qp,kp,sp,wt.data_ptr(),*args)
    def call(first,divisor,splits,mode):
        return cp8_compact.select(*data,original,packed,splits,mode,first,n//divisor,
                                  selector=select,repair=fix)
    dims={(first,divisor,s,o) for s in (4,8,12,16,24,32,48,64) for o in (0,1)}
    dims.update((p,c,steps,order) for p in (8192,12288,16384,24576,32768)
                for c in (4,8,16) if p<n)
    times={}
    for item in sorted(dims):
        y,status=call(*item)
        if status:
            print("SWEEP",m,n,*item,status,-1)
            continue
        assert torch.equal(y.sort(1).values,gold),(m,n,item)
        times[item]=[]
    for _ in range(7):
        keys=list(times)
        random.shuffle(keys)
        for item in keys:
            a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            y,status=call(*item)
            b.record()
            b.synchronize()
            assert not status
            times[item].append(a.elapsed_time(b))
    for key,samples in sorted(times.items()):
        print("SWEEP",m,n,*key,0,round(median(samples),6))


torch.manual_seed(905)
random.seed(905)
for m,n in ((4096,32768),(3962,65000),(4096,65536),(3828,130000),(4096,131072),(4096,262144)):
    run(m,n)

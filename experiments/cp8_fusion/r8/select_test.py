"""Interleave exact radix selection variants on representative candidate counts."""
import sys
import torch
from smoke import function,invoke
from statistics import median


def test(m,cap,num):
    methods={}
    args=sys.argv[1:] or ("bins4","bins8","bins16","append","bins4a","bins8a","bins16a")
    for name in ("r7_select",*("r8_"+x for x in args)):
        methods[name]=function(f"build/lib{name}.so","r7_track",5,2)
    def new(*shape):
        return torch.empty(shape,dtype=torch.int32,device="cuda")
    val=new(m,cap).float()
    ids=new(m,cap)
    order=torch.randperm(cap,device="cuda",dtype=torch.int32)
    ids[:]=order
    lens=new(m).fill_(num)
    status=new(m+2)
    out=new(m,512)
    def run(key):
        invoke(methods[key],[val,ids,lens,out,status],[m,cap])
    for sign in (-1,1):
        val[:]=(order*5317%cap).float()
        val.mul_(sign)
        if sign==-1:
            val[::2]+=cap/2
        pick=val[:,:num].topk(512,dim=1).indices
        target=ids.gather(1,pick).sort(1).values
        for key in methods:
            status.zero_()
            out.fill_(-1)
            run(key)
            assert not int(status[0])
            assert torch.equal(target,out.sort(1).values),key
        val[2,:]=0.
        val[2,1::2]=-0.
        val[3,:]=4.
        lens[4:7]=cap+1
        lens[7]=511
        for key in methods:
            status.zero_()
            run(key)
            assert int(status[0])==24 and int(status[1])==2
            assert sorted(status[2:4].tolist())==[2,3]
        lens.fill_(num)
    val.uniform_(1.,1.75)
    status.zero_()
    ref=None
    for key in methods:
        status.zero_()
        run(key)
        assert int(status[0]) in (0,8)
        good=torch.ones(m,device="cuda",dtype=torch.bool)
        good[status[2:2+int(status[1])].long()]=False
        if ref is None:
            valid=good
            ref=out.sort(1).values
        assert torch.equal(valid,good) and torch.equal(ref[valid],out.sort(1).values[valid])
    times={k:[] for k in methods}
    items=list(methods)
    for j in range(23):
        for key in items[j%len(items):]+items[:j%len(items)]:
            status.zero_()
            begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            begin.record()
            run(key)
            end.record()
            times[key].append((begin,end))
    torch.cuda.synchronize()
    for key,values in times.items():
        print("SELECT",m,cap,num,key,int((~valid).sum()),median(a.elapsed_time(b) for a,b in values[2:]))


torch.manual_seed(81731)
for shape in ((16,1024,513),(512,4096,2072),(4096,8192,2112),(4096,16384,4222),(4096,32768,8937)):
    test(*shape)

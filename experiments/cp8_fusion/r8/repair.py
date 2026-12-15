"""Exact repair on original-column tensors, including cutoff ties."""
import torch
import cp8_compact
from smoke import function
from test_compact import inputs,original,measure

repair=function("build/libr8_repair.so","r8_repair",11,4)


def check(n):
    m=128
    data=inputs(m,n)
    m19=function(f"../replay-bundle/repo/runtime/overlay-p/m19_topk_1024_{8192 if n==262144 else 4096}.so",
                 "m8_launch",5,2)
    stream=torch.cuda.current_stream().cuda_stream
    for ties in (0,1):
        if ties:
            data[3].zero_()
        for count in (1,2,3,5,16,32):
            selected=torch.randperm(m,device="cuda",dtype=torch.int32)[:count]
            base=torch.full((m,512),-1,dtype=torch.int32,device="cuda")
            out=base.clone()
            def old():
                cp8_compact.repair_rows(data,selected,base,original,m19)
            def new():
                bytes=count*(8328+(n+512)*4)
                scratch=torch.empty(bytes,dtype=torch.uint8,device="cuda")
                rc=repair(*[x.data_ptr() for x in (*data,selected,out,scratch)],original,m19,
                          m,n,count,bytes,stream)
                if rc:
                    raise RuntimeError(rc)
            old()
            first=base.clone()
            old()
            new()
            ref=int((first!=base).sum())
            raw=int((out!=base).sum())
            bad=int((out.sort(1).values!=base.sort(1).values).sum())
            ref_sorted=int((first.sort(1).values!=base.sort(1).values).sum())
            print("REPAIR",n,ties,count,ref,raw,ref_sorted,bad,measure(old),measure(new),flush=True)
            assert not bad and not ref_sorted
            assert torch.equal(out.sort(1).values,base.sort(1).values)
            publish=function("build/libr7_publish.so","r7_publish",4,4)
            slots=torch.randperm(n,device="cuda")
            def pages(v):
                z=v.index_select(0,selected)
                assert z.min()>=0 and z.max()<n
                p,r=torch.empty_like(z),torch.empty_like(z)
                assert not publish(*[t.data_ptr() for t in (z,slots,p,r)],count,8,512,512,stream)
                return p,r
            assert all(torch.equal(x,y) for x,y in zip(pages(base),pages(out)))


torch.manual_seed(421)
for width in (130000,131072,262144):
    check(width)

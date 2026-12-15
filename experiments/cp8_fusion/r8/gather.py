"""Compare fused paged load and sampling with Lightop plus a transpose."""
import torch
from lightop import dsv41_gather_index_k_fp4
from smoke import function,invoke
from test_compact import measure

gather=function("build/libr8_gather.so","r8_gather",7,5)
spread=function("build/libr8_spread.so","r8_spread",4,2)


def check(n,page,order):
    count=(n+page-1)//page+4
    cache=torch.randint(0,256,(count,page*68),device="cuda",dtype=torch.uint8)
    slots=torch.arange(n,device="cuda")
    if order:
        slots=torch.randperm(count,device="cuda")[slots//page]*page+slots%page
        slots[-5:]=slots[7:12]
    stride=(n-16384)//4096
    dense,exps=dsv41_gather_index_k_fp4(cache,slots,page)
    x,s=map(torch.empty_like,(dense,exps))
    invoke(spread,[dense,exps,x,s],[n,stride])
    y,t,a,b=map(torch.empty_like,(x,s,dense,exps))
    def base():
        k,sf=dsv41_gather_index_k_fp4(cache,slots,page)
        invoke(spread,[k,sf,y,t],[n,stride])
    old=measure(base)
    for ids in (slots,slots.int()):
        for both in (0,1):
            error=torch.zeros(1,device="cuda",dtype=torch.int32)
            def trial():
                invoke(gather,[cache,ids,y,t,a if both else None,b if both else None,error],
                       [n,stride,page,count,ids.element_size()])
            a.zero_()
            b.zero_()
            y.zero_()
            t.zero_()
            trial()
            assert not error.item() and torch.equal(x,y) and torch.equal(s,t)
            assert not both or (torch.equal(dense,a) and torch.equal(exps,b))
            print("GATHER",n,page,order,ids.element_size(),both,old,measure(trial),flush=True)
            ids=ids.clone()
            ids[5]=-1
            ids[-1]=count*page
            trial()
            assert error.item()==1
            ids=slots.to(ids.dtype)


torch.manual_seed(13)
for n in (65000,65536,130000,131072,262144):
    for page in (64,128):
        for order in (0,1):
            check(n,page,order)

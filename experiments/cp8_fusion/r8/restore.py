"""Check the full 512-element row, including the upper half and masked entries."""
import torch
from smoke import function,invoke
from test_compact import measure

torch.manual_seed(8542)
for width in (61440,65000,65536,130000,131072,262144):
    stride=(width-16384)//4096
    span=stride*4096
    for m in (1,32,3828,4096):
        base=torch.randint(0,width,(m,512),device="cuda",dtype=torch.int32)
        base[0]=torch.arange(1,513,device="cuda")
        base[-1,-4:]=torch.tensor([-1,0,span-1,span],device="cuda",dtype=torch.int32)
        ref=torch.where((base>=0)&(base<span),(base%4096)*stride+base//4096,base)
        start=base.new_zeros(m)
        stop=base.new_full((m,),width)
        for mode in ("bound","twin"):
            fn=function("build/libr8_spread_"+mode+".so","r8_restore",4,2)
            out=torch.empty_like(base)
            status=base.new_empty(1)
            def run():
                out.copy_(base)
                invoke(fn,[out,start,stop,status],[m,stride])
            for bad in (0,1,2):
                start[-1]=int(bad==1)
                stop[-1]=span-1 if bad==2 else width
                status.fill_(8)
                run()
                errors=[int((x!=y).sum()) for x,y in zip(out.chunk(2,1),ref.chunk(2,1))]
                assert errors==[0,0] and status.item()==(136 if bad else 8)
                print("RESTORE",width,m,mode,bad,int(status),*errors,measure(run) if not bad else 0,flush=True)

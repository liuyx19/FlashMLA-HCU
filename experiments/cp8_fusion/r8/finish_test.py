"""Exact top-512, logical IDs and physical pages including non-contiguous strides."""
import torch
import sys
from smoke import function, invoke
from cp8_r2 import measure

torch.manual_seed(91712)
select=function("build/libr7_select.so","r7_track",5,2)
publish=function("build/libr7_publish.so","r7_publish",4,4)
variant=sys.argv[1] if len(sys.argv)>1 else "finish"
fusion=function(f"build/libr8_{variant}.so","r8_finish",8,5)
for m,cap,count in ((16,1024,512),(512,4096,2072),(4096,8192,2112),
                    (4096,16384,4222),(4096,32768,8937)):
    def allocate(n,dtype=torch.int32):
        return torch.empty(n,device="cuda",dtype=dtype)
    scores=allocate((m,cap),torch.float32)
    ids=allocate((m,cap))
    ix=torch.arange(cap,device="cuda",dtype=torch.int32)
    ids[:]=ix
    length=allocate(m).fill_(count)
    scores[:]=(ix*5317%cap)-cap//2
    scores[1::2]*=-1
    values=allocate((m,512))
    status=allocate(m+2).zero_()
    for size,raw,stride in [(4,True,512),(8,False,640),(8,True,644)]:
        slots=allocate(cap,torch.int32 if size==4 else torch.int64)
        slots[:]=ix*15+900
        a,b,y,z=[allocate((m,stride)).fill_(-2) for _ in range(4)]
        def base():
            invoke(select,[scores,ids,length,values,status],[m,cap])
            invoke(publish,[values,slots,a,b if raw else None],[m,size,stride,stride])
        def trial():
            invoke(fusion,[scores,ids,length,values,status,slots,y,z if raw else None],
                   [m,cap,size,stride,stride])
        base()
        trial()
        assert int(status[0])==0
        assert torch.equal(a,y) and torch.equal(b,z)
        print("FINISH",m,cap,count,size,int(raw),stride,measure(base),measure(trial))
    scores[:2]=0.
    trial()
    if count>512:
        assert int(status[0])==8 and int(status[1])==2
    status.zero_()
    length[0]=cap+1
    trial()
    assert int(status[0])&16

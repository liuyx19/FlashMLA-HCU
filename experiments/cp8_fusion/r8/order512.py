"""One-wave publish test. Do not read or retain any real indices."""
import torch
from smoke import function,invoke
from test_compact import measure

torch.manual_seed(841)
reference=function("build/libr7_publish.so","r7_publish",4,4)
wave=function("build/libr8_order512.so","r8_order512",4,5)
for m,n in ((1,512),(17,1024),(512,32768),(3962,65000),(3828,130000),(4096,262144)):
    values=torch.randint(0,n,(m,512),device="cuda",dtype=torch.int32)
    values[0]=torch.arange(511,-1,-1,device="cuda")
    if m>1:
        values[1].zero_()
        values[2,0]=n-1
    expected=values.sort(1).values
    for slot_type in (torch.int32,torch.int64):
        slots=torch.randperm(n,device="cuda",dtype=slot_type)
        mapped=slots[expected.long()].int()
        for step in (512,640):
            page=torch.full((m,step),-1,device="cuda",dtype=torch.int32)
            for keep in (False,True):
                raw=torch.full_like(page,-1) if keep else None
                args=[values,slots,page,raw]
                shape=[m,slots.element_size(),step,step if keep else 0]
                def run(w):
                    if w:
                        invoke(wave,args,shape+[w])
                    else:
                        invoke(reference,args,shape)
                for w in (0,1,2,4):
                    page.fill_(-1)
                    if keep:
                        raw.fill_(-1)
                    run(w)
                    assert torch.equal(page[:,:512],mapped) and not (page[:,512:]!=-1).any()
                    if keep:
                        assert torch.equal(raw[:,:512],expected) and not (raw[:,512:]!=-1).any()
                    print("PUBLISH",m,n,slots.element_size(),step,int(keep),w,measure(lambda:run(w)),flush=True)

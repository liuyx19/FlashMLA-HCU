"""Validate a combined status/repair/publish entry, including rejected status words."""
import torch
from smoke import function
from test_compact import inputs,original,measure

repair=function("build/libr8_repair.so","r8_repair",11,4)
publish=function("build/libr7_publish.so","r7_publish",4,4)
submit=function("build/libr8_handoff.so","r8_handoff",15,6)


def check(n,m):
    data=inputs(m,n)
    m19=function(f"../replay-bundle/repo/runtime/overlay-p/m19_topk_1024_{8192 if n==262144 else 4096}.so",
                 "m8_launch",5,2)
    stream=torch.cuda.current_stream().cuda_stream
    state=torch.zeros(m+2,dtype=torch.int32,device="cuda")
    state[2:]=torch.randperm(m,device="cuda",dtype=torch.int32)
    slots=torch.randperm(n,device="cuda")
    picked=torch.randint(n,(m,512),device="cuda",dtype=torch.int32)
    out=picked.clone()
    page,raw=[torch.full((m,520),-1,device="cuda",dtype=torch.int32) for _ in range(2)]
    p,r=page.clone(),raw.clone()
    for ties in (0,1):
        if ties:
            data[3].zero_()
        for code,count in ((0,0),(8,1),(8,2),(8,5),(8,8),(8,16),(8,32),(8,33),
                           (8,0),(16,0),(10,1),(8|128,1),(128,0),(0,2)):
            state[0]=code
            state[1]=count
            # Rejected rows must not change previously valid results.
            page.fill_(-1)
            raw.fill_(-1)
            p.fill_(-1)
            r.fill_(-1)
            def old():
                status,num=state[:2].tolist()
                if status==8:
                    sz=num*(8328+4*(n+512))
                    work=torch.empty(sz,dtype=torch.uint8,device="cuda")
                    ids=state[2:2+num]
                    assert not repair(*[a.data_ptr() for a in (*data,ids,picked,work)],
                                      original,m19,m,n,num,sz,stream)
                assert not publish(picked.data_ptr(),slots.data_ptr(),p.data_ptr(),r.data_ptr(),
                                   m,8,520,520,stream)
            def new():
                sz=8*(8328+4*(n+512))
                work=torch.empty(sz,dtype=torch.uint8,device="cuda")
                return submit(*[a.data_ptr() for a in (*data,state,out,work)],original,m19,publish,
                              slots.data_ptr(),page.data_ptr(),raw.data_ptr(),m,n,8,520,520,sz,stream)
            out.copy_(picked)
            before=out.clone()
            rc=new()
            accepted=(code==0 and not count) or (code==8 and 0<count<=8)
            assert rc==(count if accepted else 33)
            if accepted:
                old()
                bm,tm=measure(old),measure(new)
            else:
                assert torch.equal(out,before)
                bm=tm=0
            assert torch.equal(page,p) and torch.equal(raw,r)
            print("HANDOFF",m,n,ties,code,count,rc,bm,tm,flush=True)


torch.manual_seed(978)
for size,rows in ((130000,3828),(131072,4096),(262144,4096)):
    check(size,rows)

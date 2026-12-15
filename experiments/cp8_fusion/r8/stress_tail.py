"""Exact signed INT8 stress for all supported row counts. Does not require snapshots."""
import sys
import torch
from smoke import function, invoke
from pathlib import Path
from cp8_r2 import measure

sys.path.insert(0,str(Path("../replay-bundle/repo/runtime/vendor/sglang/kernels/ops/attention").resolve()))
from deepseek_v4_rope import apply_rotary_emb_triton

torch.manual_seed(147)
libraries = sys.argv[1:] or ["tail","safetail"]
main = {k:function("build/libr8_"+k+".so","r8_tail",7,3) for k in libraries}
index = {k:function("build/libr8_"+k.replace("tail","joint")+".so","r8_index",5,1)
         for k in libraries}
errors=[]
for k,n,g,cfg,rotate in [(5120,1792,1,2,False),(1280,32768,1,3,True),
                         (1280,32768,1,1,True),(4096,8192,8,1,False),
                         (8192,5120,1,1,False),(1280,4096,1,1,False)]:
    def data(shape):
        return torch.randint(-128,128,shape,device="cuda",dtype=torch.int8)
    pos=torch.randperm(128,device="cuda")[:16] if rotate else None
    table=torch.randn((128,32,2),device="cuda") if rotate else None
    w=data((n,k))
    w[:2].fill_(-128)
    w[2:4].fill_(127)
    sw=torch.rand(n,device="cuda")
    count=0
    for m in list(range(1,17))+[16]*4:
        a=data((m,g,k))
        if m>=4:
            a[0].zero_()
            a[-1].fill_(127)
            a[-2].fill_(-128)
        sx=torch.rand((m,g),device="cuda")
        dots=torch.bmm(a.transpose(0,1).double(),
                       w.view(g,n//g,k).transpose(1,2).double()).transpose(0,1).float()
        u,v=sx[:,:,None],sw.view(g,n//g)
        ref=(dots*(u*v) if k==8192 else (dots*u)*v).bfloat16().reshape(m,n).contiguous()
        if rotate:
            apply_rotary_emb_triton(ref.view(m,64,512)[...,-64:],torch.view_as_complex(table),
                                    positions=pos[:m],inverse=False)
        for name in libraries:
            out=torch.empty_like(ref)
            def run():
                if n==4096:
                    invoke(index[name],[a,w,sx,sw,out],[m])
                else:
                    invoke(main[name],[a,w,sx,sw,out,pos,table],[m,k,cfg])
            for _ in range(3):
                out.fill_(float("nan"))
                run()
                diff=int((out.view(torch.int16)!=ref.view(torch.int16)).sum())
                if diff:
                    errors.append((name,m,k,n,cfg,diff,int((out!=ref).sum()),
                                   int(torch.signbit(ref[0]).sum()),int(torch.signbit(out[0]).sum())))
                    print("MISMATCH",errors[-1])
            if m in (1,3,16):
                print("STRESS",name,m,k,n,cfg,diff,measure(run))
        count+=3
    print("CHECKED",count,k,n,cfg,len(errors))
assert not errors,errors[:8]

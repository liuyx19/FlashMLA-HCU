"""One-card accuracy and event microbenchmarks, no inference data retained."""
import torch
from smoke import function, invoke
from cp8_r2 import measure
from cp8_query import rotary
from cp8_r6 import small

fn=function("build/libr8_tail.so","r8_tail",7,3)
torch.manual_seed(1620)
errors=[]


def test(m,k,n,g,rotate):
    def data(shape):
        return torch.randint(-127,128,shape,device="cuda",dtype=torch.int8)
    a=data((m,g,k))
    w=data((n,k))
    sx=torch.rand((m,g),device="cuda")
    sw=torch.rand(n,device="cuda")
    # Integer products converted to float64 are exact for these K values.
    act=a.transpose(0,1).double()
    weight=w.reshape(g,n//g,k).double()
    dots=torch.bmm(act,weight.transpose(1,2)).transpose(0,1).float()
    u=sx[:,:,None]
    v=sw.view(g,n//g)
    ref=(dots*(u*v) if k==8192 else (dots*u)*v).bfloat16().reshape(m,n).contiguous()
    pos=table=None
    if rotate:
        pos=torch.arange(m,device="cuda")
        table=torch.randn((m,32,2),device="cuda")
        rotary[(m,8)](ref,pos,table,8,num_warps=2,num_stages=1,enable_fp_fusion=False)
    out=torch.empty_like(ref)
    def old():
        value=small(a,w,sx,sw,4,int(k!=8192),g)
        if rotate:
            rotary[(m,8)](value,pos,table,8,num_warps=2,num_stages=1,enable_fp_fusion=False)
        return value

    assert torch.equal(old().view(torch.int16),ref.view(torch.int16))
    base=measure(old)
    for cfg in range(4):
        out.fill_(float("nan"))
        def run():
            invoke(fn,[a,w,sx,sw,out,pos,table],[m,k,cfg])
        run()
        diff=int((out.view(torch.int16)!=ref.view(torch.int16)).sum())
        print("TAIL",m,k,n,int(rotate),cfg,diff,base,measure(run))
        if diff:
            bad=out.view(torch.int16)!=ref.view(torch.int16)
            i,j=bad.nonzero()[0].tolist()
            print("BAD",m,k,cfg,i,j,float(out[i,j]),float(ref[i,j]),int(out.isnan().sum()),
                  float((out.float()-ref.float()).abs().max()),bad.sum(1).tolist())
            errors.append((m,k,rotate,cfg))


for t in (16,1,3,8,16,16,16,16):
    for shape in [(5120,1792,1,False),(1280,32768,1,False),(4096,8192,8,False),
                  (8192,5120,1,False),(1280,32768,1,True)]:
        test(t,*shape)
assert not errors,errors

"""Check the combined query projections against the tested R8 separate HIP calls."""
import torch
from smoke import function,invoke
from cp8_r2 import measure
torch.manual_seed(94243)
dual=function("build/libr8_dual.so","r8_dual",10,2)
single=function("build/libr8_tail.so","r8_tail",7,3)
index=function("build/libr8_joint.so","r8_index",5,1)
for t in (1,3,8,16,16,16):
    def rng(n):
        return torch.randint(-128,128,(n,1280),device="cuda",dtype=torch.int8)
    x,w,v=map(rng,(t,32768,4096))
    if t==16:
        x[-1].zero_()
    def rand(n):
        return torch.rand(n,device="cuda")
    sx,sw,sv=map(rand,(t,32768,4096))
    pos=torch.randperm(128,device="cuda")[:t]
    f=torch.randn((128,32,2),device="cuda")
    a=torch.empty((t,32768),device="cuda",dtype=torch.bfloat16)
    b=torch.empty((t,4096),device="cuda",dtype=torch.bfloat16)
    invoke(single,[x,w,sx,sw,a,pos,f],[t,1280,3])
    invoke(index,[x,v,sx,sv,b],[t])
    y,z=torch.empty_like(a),torch.empty_like(b)
    args=[x,w,sx,sw,y,pos,f,v,sv,z]
    for mode in range(4):
        def run():
            invoke(dual,args,[t,mode])
        for _ in range(3):
            y.fill_(float("nan"))
            z.fill_(float("nan"))
            run()
            for lhs,rhs in ((a,y),(b,z)):
                assert torch.equal(lhs.view(torch.int16),rhs.view(torch.int16)),(t,mode)
        print("DUAL",t,mode,measure(run))

"""FP4 layout test. Always compare all score entries, including masks and signed zero."""
import sys
import torch
from smoke import function, invoke
from test_compact import original,measure


def test(m,n,split,order):
    q=torch.randn((m,32,128),device="cuda",dtype=torch.bfloat16)
    w=torch.randn((m,32),device="cuda")
    k=torch.randint(0,256,(n,64),device="cuda",dtype=torch.uint8)
    sf=torch.randint(118,129,(n,4),device="cuda",dtype=torch.uint8).view(torch.int32)
    start=torch.zeros(m,device="cuda",dtype=torch.int32)
    end=n-torch.arange(m,device="cuda",dtype=torch.int32)%257
    gold=torch.empty((m,n),device="cuda")
    out=torch.empty_like(gold)
    a=torch.empty_like(q)
    b=torch.empty((n,128),device="cuda",dtype=q.dtype)
    wt=torch.empty_like(w)
    def reference():
        invoke(original,[q,k,sf,w,start,end,gold],[m,n,n,split,order])
    reference()
    for lib in sys.argv[1:] or ("panel4","panel8","panel4d","panel8d"):
        encode=function(f"build/libr8_{lib}.so","r8_panels",7,2)
        compute=function(f"build/libr8_{lib}.so","r8_panel_score",5,3)
        def pack():
            invoke(encode,[q,k,sf,w,a,b,wt],[m,n])
        def score():
            invoke(compute,[a,b,wt,end,out],[m,n,split])
        def full():
            pack()
            score()
        if lib.endswith("z"):
            full()
            each=m*n//16
            assert out.flatten()[:each].isfinite().all()
            first=out.flatten()[:each].clone()
            out.fill_(float("nan"))
            score()
            assert torch.equal(first,out.flatten()[:each])
            print("PROBE",m,n,split,lib,measure(score),measure(full))
            continue
        for _ in range(4):
            out.fill_(float("nan"))
            full()
            bad=gold.view(torch.int32)!=out.view(torch.int32)
            if bad.any():
                i,j=bad.nonzero()[0].tolist()
                print("FAIL",lib,m,n,int(bad.sum()),i,j,float(gold[i,j]),float(out[i,j]))
                break
        else:
            print("PANEL",m,n,split,lib,0,measure(reference),measure(pack),measure(score),measure(full))


torch.manual_seed(831)
for shape in ((128,4096,2,1),(1024,262144,8,1),(2048,131072,8,0),(4096,65536,16,0)):
    test(*shape)

"""K reuse vs head-major input. Include the packing cost in the second timing."""
import torch
import sys
from smoke import function, invoke
from cp8_r2 import measure


def layout(q, w, kind):
    if kind=="wide":
        return q,w
    a = q
    if kind == "qw":
        a = q.view(-1,32,32,128).transpose(1,2).contiguous()
    if kind == "lanes":
        a = q.view(-1,8,4,32,2,64).permute(0,3,4,2,1,5).contiguous()
    return a, w.view(-1,32,32).transpose(1,2).contiguous()


def test(m,n,splits,mode):
    q = torch.randn((m,32,128),device="cuda",dtype=torch.bfloat16)
    w = torch.randn((m,32),device="cuda")
    k = torch.randint(0,256,(n,64),device="cuda",dtype=torch.uint8)
    s = torch.randint(118,129,(n,4),device="cuda",dtype=torch.uint8).view(torch.int32)
    start = torch.zeros(m,device="cuda",dtype=torch.int32)
    end = n - torch.arange(m,device="cuda",dtype=torch.int32) % 257
    ref = torch.empty((m,n),device="cuda")
    tmp = torch.empty_like(ref)
    orig = function("../replay-bundle/repo/runtime/standalone/dg-three/score.so","dg_hist_score",7,5)

    def run(kernel, pair, dst):
        a,b = pair
        invoke(kernel,[a,k,s,b,start,end,dst],[m,n,n,splits,mode])

    parent = lambda:run(orig,(q,w),ref)
    parent()
    for kind in (sys.argv[1:] or ("w","qw","lanes")):
        kernel = function(f"build/libr8_dense_{kind}.so","dg_hist_score",7,5)
        packed = layout(q,w,kind)
        pure = lambda:run(kernel,packed,tmp)
        full = lambda:run(kernel,layout(q,w,kind),tmp)
        tmp.fill_(float("nan"))
        full()
        diff = int((tmp.view(torch.int32)!=ref.view(torch.int32)).sum())
        print("LAYOUT",m,n,kind,diff,measure(parent),measure(pure),measure(full))
        assert not diff


torch.manual_seed(8111)
for shape in ((4096,32768,32,1),(4096,65536,16,0),(2048,131072,8,0),(1024,262144,8,1)):
    test(*shape)

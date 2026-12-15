"""Exercise the R8 high-bit cutoff with real score ABI and adversarial prefixes."""
import torch
from smoke import function, invoke
from test_compact import inputs

torch.manual_seed(16255)
m,first,n,cap=1024,8192,8320,2048
q,k,sf,w,ks,ke=inputs(m,n)
w.normal_()
wt=w.view(-1,32,32).transpose(1,2).contiguous()
limit=torch.empty_like(ks,dtype=torch.float32)
vals=torch.empty((m,cap),device="cuda")
ids=torch.empty_like(vals,dtype=torch.int32)
counts=torch.empty_like(ks)
invalid=torch.empty_like(ks[:1])
variants={name:function("build/libr8_"+name+".so","r7_compact",12,6)
          for name in ("pack_w","refine_w","bin_w")}
for mode in ("mixed","up","down","negative","zero","inf","nan"):
    scores=torch.randn((m,first),device="cuda")
    if mode=="up":
        scores[:,:256]+=1e6
    if mode=="down":
        scores[:,:256]-=1e6
    if mode=="negative":
        scores=-scores.abs()
    if mode=="zero":
        scores.zero_()
    if mode=="inf":
        scores[:,42]=float("inf")
    if mode=="nan":
        scores[:,43]=float("nan")
    for name,op in variants.items():
        invalid.zero_()
        invoke(op,[q,k,sf,wt,ks,ke,scores,limit,vals,ids,counts,invalid],
               [m,n,first,cap,8,0])
        if name=="pack_w":
            ref=limit.clone()
            size=counts.clone()
            flag=int(invalid)
        diff=int((ref.view(torch.int32)!=limit.view(torch.int32)).sum())
        delta=int((size!=counts).sum())
        print("BOUNDS",name,mode,diff,delta,int(invalid),int(counts.max()))
        if name=="refine_w":
            assert diff==delta==0 and int(invalid)==flag
            if mode=="zero":
                assert flag&2
            if mode in ("nan","inf"):
                assert flag&1

for tail in ("","_tails"):
    op=function("build/libr8_guard_w"+tail+".so","r8_checked",13,6)
    scores.normal_()
    for delta in (0,-1):
        invalid.zero_()
        lengths=ke.clone()
        lengths[0]+=delta
        invoke(op,[q,k,sf,wt,lengths,ks,ke,scores,limit,vals,ids,counts,invalid],
               [m,n,first,cap,8,0])
        print("GUARD",tail,delta,int(invalid))
        assert int(invalid)==(32 if delta else 0)

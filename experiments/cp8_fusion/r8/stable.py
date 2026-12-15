"""Compare CSA packing, ordering and repeatability with independent BF16 replay."""
import ctypes as ct
import sys
import torch
import cp8_r4
from test_compact import measure
from smoke import function,invoke


def check(m,n,ragged):
    def rnd(*shape):
        return torch.randn(shape,device="cuda",dtype=torch.bfloat16)
    stream=torch.cuda.current_stream().cuda_stream
    q,kv=rnd(m,64,512),rnd(n,512)
    pos=torch.arange(m,device="cuda")
    idx=torch.randint(n,(m,1,640),device="cuda",dtype=torch.int32)
    if ragged:
        idx[...,::27]=-1
        idx[...,1::27]=n
        idx[...,2::27]=15
    lens=torch.randint(17,641,(m,),device="cuda",dtype=torch.int32) if ragged else None
    if ragged and m<=16:
        lens[0]=0
        if m>1:
            lens[1]=2
            idx[1,0,1]=1
    mask=(idx>=0)&(idx<n)
    if lens is not None:
        mask&=torch.arange(640,device="cuda")<lens.view(-1,1,1)
    b=torch.where(mask,idx>>max(0,(n-1).bit_length()-6),64)
    expected=torch.where(mask,idx,-1).gather(-1,b.argsort(dim=-1,stable=True))
    length=mask.sum((1,2),dtype=torch.int32)
    theta=torch.rand((m,32),device="cuda")
    table=torch.stack([theta.cos(),theta.sin()],-1)
    sink=torch.randn(64,device="cuda")
    order=torch.full_like(idx,-1)
    z=torch.empty((m,8,4096),device="cuda",dtype=torch.int8)
    s=torch.empty((m,8),device="cuda")
    mx=torch.empty((m,64),device="cuda")
    lse=torch.empty_like(mx)
    parent=cp8_r4.library("split_csa")
    trial=ct.CDLL("build/libr8_stable_csa.so").cp8_csa_pack
    trial.argtypes=parent.argtypes
    ref=cp8_r4.library("split_replay")
    pack=function("../replay-bundle/repo/runtime/overlay-p/m77-rope-quant-bucket/quantize.so",
                  "scnet_inverse_rope_quantize_padded",5,4)
    tail=(m,n,640,512**-0.5,stream)
    def ptr(*args):
        return [x.data_ptr() if x is not None else None for x in args]
    def call(fn,save=False):
        rc=fn(*ptr(order if save else None,pos,table,s,q,kv,idx,sink,lens,z,mx,lse),*tail)
        assert rc==0,rc
    call(trial,True)
    assert torch.equal(order,expected),int((order!=expected).sum())
    buf=torch.empty_like(q)
    y,ys,ym,yl=map(torch.empty_like,(z,s,mx,lse))
    assert not ref(*ptr(q,kv,order,sink,length,buf,ym,yl),*tail)
    invoke(pack,[buf,y,ys,pos,table],[m*8,m,4096,128])
    def errors():
        return [int((a.view(torch.uint8)!=b.view(torch.uint8)).sum())
                for a,b in ((z,y),(s,ys),(mx,ym),(lse,yl))]
    diff=errors()
    print("CHECK",m,n,ragged,diff,flush=True)
    assert sum(diff)==0
    for fn,name in ((parent,"parent"),(trial,"stable")):
        call(fn,True)
        prev=[x.clone() for x in (order,z,s,mx,lse)]
        counts=[0]*len(prev)
        for _ in range(8):
            order.fill_(-1)
            call(fn,True)
            for i,(x,last) in enumerate(zip((order,z,s,mx,lse),prev)):
                counts[i]+=int(not torch.equal(x.view(torch.uint8),last.view(torch.uint8)))
        if fn==trial:
            assert not any(counts)
        print("ORDER",m,n,int(ragged),name,*counts,measure(lambda:call(fn)),flush=True)


torch.manual_seed(8347)
shapes=((1,8192),(3,16384),(8,32769),(16,262144)) if "tail" in sys.argv else ((512,16384),(1024,32769),(4096,262144))
for t,n in shapes:
    for ragged in (False,True):
        check(t,n,ragged)

"""Joint cost of WoA, per-tile BF16 extrema and a second pass over all eight groups."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
import cp8_fusion as old
from test_compact import measure


@triton.jit
def extrema(Q,W,C,X,S,L,T,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,
            GROUP:tl.constexpr,PART:tl.constexpr):
    pid=tl.program_id(0)
    mt=tl.cdiv(T,BM)
    nt:tl.constexpr=1024//BN
    if GROUP==0:
        g=pid//(mt*nt)
        tile=pid%nt
        block=pid//nt%mt
    elif GROUP==1:
        g=pid//(mt*nt)
        tile=pid//mt%nt
        block=pid%mt
    else:
        g=pid//nt%8
        tile=pid%nt
        block=pid//(8*nt)
    m=block*BM+tl.arange(0,BM)
    i=tl.where(m<T,m,0)
    n=g*1024+tile*BN+tl.arange(0,BN)
    k=tl.arange(0,BK)
    z=tl.full((BM,BN),0,tl.int32)
    for t in range(4096//BK):
        a=tl.load(Q+(i[:,None]*8+g)*4096+t*BK+k[None,:])
        b=tl.load(W+n[None,:]*4096+t*BK+k[:,None])
        z=tl.dot(a,b,z,out_dtype=tl.int32)
    sx=tl.load(X+i*8+g)
    sw=tl.load(S+n)
    v=((z.to(tl.float32)*sx[:,None])*sw[None,:]).to(tl.bfloat16)
    tl.store(C+m[:,None]*8192+n[None,:],v,m[:,None]<T)
    if PART:
        peak=tl.max(tl.abs(v.to(tl.float32)),1)
        tl.store(L+m*(8*nt)+g*nt+tile,peak,m<T)


@triton.jit
def requant(X,Q,S,L,BN:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)
    cols=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
    cnt:tl.constexpr=8192//BN
    peak=tl.load(L+i*cnt+tl.arange(0,cnt))
    v=tl.load(X+i*8192+cols).to(tl.float32)
    maximum=tl.maximum(tl.max(peak,0),1e-10)
    tl.store(Q+i*8192+cols,libdevice.nearbyint(v*(127/maximum)).to(tl.int8))
    if tl.program_id(1)==0:
        tl.store(S+i,maximum/127)


def trial(t):
    def data(*sh):
        return torch.randint(-127,128,sh,device="cuda",dtype=torch.int8)
    x,w=data(t,8,4096),data(8192,4096)
    xs,sw=torch.rand((t,8),device="cuda")/128,torch.rand(8192,device="cuda")/128
    z=torch.empty((t,8192),dtype=torch.bfloat16,device="cuda")
    y,s=data(t,8192),torch.empty(t,device="cuda")
    l=torch.empty((t,128),device="cuda")
    rz,ry,rs=map(torch.empty_like,(z,y,s))
    def old_quant(a,b,c):
        old.requant_bf16[(t,)](a,b,c,num_warps=8,num_stages=1,enable_fp_fusion=False)
    def control():
        old.grouped_mm[(triton.cdiv(t,128)*8,8)](
            x,w,rz,xs,sw,t,128,128,128,True,num_warps=8,num_stages=2)
        old_quant(rz,ry,rs)
    control()
    for bm,bn,bk,waves in ((128,128,128,8),(128,256,64,8),(128,128,64,4),(256,128,64,8),
                            (64,128,128,4),(128,64,128,4)):
        for group in (0,1,2):
            for block in (0,2048,8192):
                def run():
                    compiled=extrema[(triton.cdiv(t,bm)*(8192//bn),)](
                        x,w,z,xs,sw,l,t,bm,bn,bk,group,block>0,num_warps=waves,num_stages=2)
                    if block:
                        requant[(t,8192//block)](z,y,s,l,bn,block,num_warps=8 if block>2048 else 4,
                                                num_stages=1,enable_fp_fusion=False)
                    else:
                        old_quant(z,y,s)
                    return compiled
                try:
                    obj=run()
                except triton.runtime.errors.OutOfResources:
                    print("SKIP",bm,bn,bk,waves,group,block)
                    continue
                bad=sum(int((a!=b).sum()) for a,b in ((z.view(torch.int16),rz.view(torch.int16)),(y,ry),
                                                     (s.view(torch.int32),rs.view(torch.int32))))
                print("EPI",t,bm,bn,bk,waves,group,block,obj.n_regs,obj.n_spills,bad,
                      measure(control),measure(run),flush=True)
                assert bad==0


if __name__=="__main__":
    torch.manual_seed(8307)
    for t in (4096,3962,2048,1024):
        trial(t)

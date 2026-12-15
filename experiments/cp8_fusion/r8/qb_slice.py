"""Measure the cost of separating the 64 rotated coordinates of every 512-column head."""
import sys
import torch
import triton
import triton.language as tl
import cp8_query
from test_compact import measure


@triton.jit
def sliced(A,W,SX,SW,Y,P,F,M,
           BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,
           TAIL:tl.constexpr,ROT:tl.constexpr,SWAP:tl.constexpr):
    pid=tl.program_id(0)
    groups:tl.constexpr=1 if ROT else (512-TAIL)//BN
    if SWAP:
        block=pid%(64*groups)
        r=pid//(64*groups)
    else:
        block=pid//tl.cdiv(M,BM)
        r=pid%tl.cdiv(M,BM)
    m=r*BM+tl.arange(0,BM)
    if ROT:
        base=block*512+512-TAIL
    else:
        base=block//groups*512+block%groups*BN
    d=tl.arange(0,BN)
    n=base+d
    k=tl.arange(0,BK)
    # Only the final tile needs a safe row index. Keep the unit-stride K dimension.
    i=tl.where(m<M,m,0)
    z=tl.full((BM,BN),0,tl.int32)
    for step in range(1280//BK):
        a=tl.load(A+i[:,None]*1280+k[None,:]+step*BK)
        b=tl.load(W+n[None,:]*1280+k[:,None]+step*BK)
        z=tl.dot(a,b,z,out_dtype=tl.int32)
    sx=tl.load(SX+i)
    sw=tl.load(SW+n)
    out=(z.to(tl.float32)*(sx[:,None]*sw[None,:])).to(tl.bfloat16)
    if ROT:
        pos=tl.load(P+i)
        freq=tl.load(F+pos[:,None]*64+(d%64)[None,:])
        c,s=tl.split(tl.reshape(freq,(BM,BN//2,2)))
        x,y=tl.split(tl.reshape(out.to(tl.float32),(BM,BN//2,2)))
        rx=tl.fma(x,c,-y*s)
        ry=tl.fma(y,c,x*s)
        turned=tl.reshape(tl.join(rx,ry),(BM,BN)).to(tl.bfloat16)
        out=tl.where((d>=BN-64)[None,:],turned,out)
    tl.store(Y+m[:,None]*32768+n[None,:],out,m[:,None]<M)


def trial(m):
    n=32768
    a=torch.randint(-127,128,(m,1280),device="cuda",dtype=torch.int8)
    w=torch.randint(-127,128,(n,1280),device="cuda",dtype=torch.int8)
    sx=torch.rand((m,),device="cuda")
    sw=torch.rand((n,),device="cuda")
    ref=torch.empty((m,n),device="cuda",dtype=torch.bfloat16)
    out=torch.empty_like(ref)
    pos=torch.randperm(m,device="cuda")
    table=torch.randn((m,32,2),device="cuda")
    def control():
        bm,bn,bk=(256,128,64) if m>=3072 else ((128,256,64) if m>1025 else (128,128,128))
        cp8_query.expand[(triton.cdiv(m,bm)*(n//bn),)](a,w,sx,sw,ref,pos,table,m,bm,bn,bk,
                                           True,2,2,num_warps=8,num_stages=2)
    control()
    for tail in (64,128,256):
        for bm,bn,bk,nw in ((256,128,64,8),(128,128,128,8),(128,128,64,4),(128,256,64,8),
                            (128,64,128,4),(256,64,64,4)):
            if (512-tail)%bn:
                continue
            for swap in (0,1):
                def run():
                    ts=[]
                    for rot,width,rows,waves,depth in ((False,bn,bm,nw,bk),
                                                      (True,tail,128,4 if tail==64 else 8,128 if tail<=128 else 64)):
                        blocks=64 if rot else 64*((512-tail)//bn)
                        compiled=sliced[(triton.cdiv(m,rows)*blocks,)](
                              a,w,sx,sw,out,pos,table,m,rows,width,depth,tail,rot,swap,
                              num_warps=waves,num_stages=2,enable_fp_fusion=False)
                        ts.append(compiled)
                    return ts
                out.fill_(float("nan"))
                code=run()
                bad=int((ref.view(torch.int16)!=out.view(torch.int16)).sum())
                assert not bad,(m,tail,bm,bn,bk,nw,swap,bad)
                print("QSLICE",m,tail,bm,bn,bk,nw,swap,bad,
                      *[k.n_regs for k in code],measure(control),measure(run),flush=True)


if __name__=="__main__":
    torch.manual_seed(813105)
    for size in map(int,sys.argv[1:] or [4096,3828,2048,1024]):
        trial(size)

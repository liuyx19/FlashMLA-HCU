"""Use the live prefill tensors, never synthetic shapes, to select CP8 GEMMs."""
import os
import torch
import triton
import triton.language as tl
from cp8_r2 import measure

# M, N, K, waves, stages, order, scale order
tiles = [
 (128,256,64,8,2,0,0), (128,256,64,8,2,0,1), (128,256,64,8,2,0,2),
 (128,256,64,8,2,1,0), (128,256,64,8,2,2,0), (128,128,64,4,2,0,0),
 (128,128,64,4,2,1,0), (256,128,64,8,2,0,0), (64,256,64,4,2,0,0),
 (64,128,128,4,2,0,0), (64,256,64,8,2,0,0), (128,128,64,4,3,0,0),
 (32,128,64,4,2,0,0), (16,256,64,4,2,0,0), (16,128,128,4,2,0,0),
]
tiles.extend([(*tiles[i][:-1], order) for i in (12,13,14) for order in (1,2)])
seen = set()


@triton.jit
def linear(A,B,SA,SB,C,T,N:tl.constexpr,K:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,
           BK:tl.constexpr,ORDER:tl.constexpr,SCALE:tl.constexpr):
    p = tl.program_id(0)
    mt = tl.cdiv(T,BM)
    if ORDER == 0:
        mi, ni = p % mt, p // mt
    elif ORDER == 1:
        mi, ni = p // (N//BN), p % (N//BN)
    else:
        group = p // (8*(N//BN))
        count = tl.minimum(mt-group*8,8)
        mi = group*8 + p % count
        ni = (p % (8*(N//BN))) // count
    m = mi*BM + tl.arange(0,BM)
    n = ni*BN + tl.arange(0,BN)
    j = tl.arange(0,BK)
    acc = tl.full((BM,BN),0,tl.int32)
    for i in range(K//BK):
        a = tl.load(A+(m[:,None]%T)*K+i*BK+j[None,:])
        b = tl.load(B+n[None,:]*K+i*BK+j[:,None])
        acc = tl.dot(a,b,acc,out_dtype=tl.int32)
    sx = tl.load(SA+m,m<T,0.)
    sw = tl.load(SB+n)
    if SCALE == 0:
        z = acc.to(tl.float32)*(sx[:,None]*sw[None,:])
    elif SCALE == 1:
        z = (acc.to(tl.float32)*sx[:,None])*sw[None,:]
    else:
        z = (acc.to(tl.float32)*sw[None,:])*sx[:,None]
    tl.store(C+m[:,None]*N+n[None,:],z.to(tl.bfloat16),m[:,None]<T)


def run(a,b,sa,sb,idx):
    t,k = a.shape
    n = b.shape[1]
    bm,bn,bk,waves,stages,order,scale = tiles[idx]
    z = torch.empty((t,n),device=a.device,dtype=torch.bfloat16)
    linear[(triton.cdiv(t,bm)*(n//bn),)](a,b,sa,sb,z,t,n,k,bm,bn,bk,order,scale,
                                         num_warps=waves,num_stages=stages)
    return z


def install():
    from sglang.srt.layers.quantization.compressed_tensors import quant_ops as ops
    original = ops.triton_scaled_mm

    def mm(a,b,scale_a,scale_b,out_dtype,bias=None,best_config=None):
        import cp8_fusion as state
        def parent():
            return original(a,b,scale_a,scale_b,out_dtype,bias,best_config)
        t,k = a.shape
        n = b.shape[1]
        if not os.getenv("CP8_TUNE_MM") and not state.round3():
            return parent()
        if ((k,n) not in ((8192,5120),(5120,1792),(1280,32768)) or not t or bias is not None
                or a.dtype!=torch.int8 or b.dtype!=torch.int8 or out_dtype!=torch.bfloat16
                or b.stride()!=(1,k) or not a.is_contiguous() or not scale_a.is_contiguous()
                or not scale_b.is_contiguous() or scale_a.numel()!=t or scale_b.numel()!=n):
            return parent()
        if state.round3():
            if t > 16 or k == 8192 or (k == 1280 and state.variant != 'r3q'):
                return parent()
            idx = 15 if state.variant == 'r3final' else (12 if k == 5120 else 14)
            answer = run(a,b,scale_a,scale_b,idx)
            if state.audit and not torch.equal(answer,parent()):
                raise ValueError(("r3 linear", t,k,n))
            state.small_hits += 1
            return answer
        if k != 1280 and (t,k) not in seen:
            seen.add((t,k))
            ref = parent()
            if os.getenv('CP8_SCALE_SCREEN'):
                ids = list(range(15,21))
            else:
                ids = list(range(12)) if t>=512 else [12,13,14]
            for idx in [-1]+ids:
                try:
                    fn = parent if idx<0 else lambda:run(a,b,scale_a,scale_b,idx)
                    diff = int((ref!=fn()).sum())
                    ms = measure(fn)
                    print(f"R3MM {torch.distributed.get_rank()} {t} {k} {idx} {diff} {ms}",flush=True)
                except Exception as e:
                    print(f"R3ERR {idx} {str(e)[-180:]}",flush=True)
        return parent()
    ops.triton_scaled_mm = mm

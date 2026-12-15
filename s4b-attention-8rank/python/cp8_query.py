"""INT8 expansion experiments on the original query operands."""
import os
import torch
import triton
import triton.language as tl
from cp8_r2 import measure

screen = os.getenv('CP8_Q_SCREEN', '')
tested = set()
hits = 0
large_fast = None


@triton.jit
def rotary(Z,P,F,ROWS:tl.constexpr):
    t = tl.program_id(0)
    r = tl.program_id(1)*ROWS + tl.arange(0,ROWS)
    d = tl.arange(0,64)
    ptr = Z + t*32768 + r[:,None]*512 + 448 + d[None,:]
    val = tl.load(ptr).to(tl.float32)
    freq = tl.load(F + tl.load(P+t)*64 + d)
    c,s = tl.split(tl.reshape(freq,(32,2)))
    x,y = tl.split(tl.reshape(val,(ROWS,32,2)))
    xo = tl.fma(x,c[None,:],-y*s[None,:])
    yo = tl.fma(y,c[None,:],x*s[None,:])
    tl.store(ptr, tl.reshape(tl.join(xo,yo),(ROWS,64)).to(tl.bfloat16))


def direct(a,b,sa,sb,positions,table,ops,name):
    z=ops.triton_scaled_mm(a,b.t(),sa,sb,torch.bfloat16)
    if name == "vendor":
        from sglang.kernels.ops.attention.dsv4 import fused_rope_inplace
        fused_rope_inplace(z.view(len(a),64,512)[...,-64:],None,table,positions=positions)
    else:
        rows,waves = map(int,name.split('_')[1:])
        rotary[(len(a),64//rows)](z,positions,torch.view_as_real(table),rows,
                                  num_warps=waves,num_stages=1,enable_fp_fusion=False)
    return z


def enabled(t):
    import cp8_fusion
    return (cp8_fusion.variant in ("r2", "r2paired") or cp8_fusion.round3()) and 512 <= t <= 4096


stripe = None


def fused(a,b,sa,sb,positions,table,ops):
    global hits
    import cp8_fusion
    import cp8_r4
    if cp8_r4.mode in ("r4","r4pack"):
        cp8_r4.angular_input = positions,torch.view_as_real(table)
    t = len(a)
    import cp8_r7
    import cp8_r8
    if (cp8_r8.active and cp8_r8.options.get("CP8_R8_LT") and
            int(cp8_r8.options["CP8_R8_LT"]) <= t <= 4096):
        from cp8_r8_lt import project
        out=project(a,b,sa,sb,positions,table,ops)
        if out is not None:
            hits += 1
            return out
    z = cp8_r7.empty("query",(t,32768),a.device,torch.bfloat16)
    bm,bn = (256,128) if cp8_fusion.round3() and t >= 3072 else (128,256)
    import cp8_r6
    bk = 64
    if cp8_r6.enabled and (cp8_r6.tuned or cp8_r6.final) and t <= 1025:
        bm,bn,bk = 128,128,128
    grid = (triton.cdiv(t,bm)*(32768//bn),)
    args = (a,b,sa,sb,z,positions,torch.view_as_real(table),t,
            bm,bn,bk,True,2,0 if cp8_fusion.variant == "r2" else 2)
    if stripe is not None and t>=3072 and stripe(args):
        pass
    elif cp8_r7.enabled and t >= 2048 and cp8_r7.projection("qb",args[:7],lambda: expand[grid](*args,num_warps=8,num_stages=2)):
        pass
    elif cp8_r6.enabled and (not cp8_r6.final or t <= 1025 or (large_fast and large_fast("qb"))):
        cp8_r6.fast(expand,grid,args,7,num_warps=8,num_stages=2)
        cp8_r6.hits.append("expand128" if bk==128 else "expand")
    else:
        expand[grid](*args,num_warps=8,num_stages=2)
    if cp8_fusion.audit:
        from sglang.kernels.ops.attention.dsv4 import fused_rope_inplace
        ref=ops.blaslt_scaled_mm(a,b,scale_a=sa,scale_b=sb,out_dtype=torch.bfloat16,bias=None)
        fused_rope_inplace(ref.view(t,64,512)[...,-64:],None,table,positions=positions)
        if not torch.equal(z,ref):
            raise ValueError(("round2 Q", t, int((z!=ref).sum())))
    hits += 1
    return z


configs = {
    'q128': (128,256,64,8,2,False),
    'q64': (64,256,64,4,2,False),
    'qdeep': (64,128,128,4,2,False),
    'rot128': (128,256,64,8,2,True),
    'rot64': (64,128,64,4,2,True),
    'rotwide': (64,256,64,4,2,True),
    'weight': (128,256,64,8,2,True),
    'scales': (128,256,64,8,2,True),
    'masked': (128,256,64,8,2,True),
    'paired': (128,256,64,8,2,True),
    'pair3': (128,256,64,8,3,True),
    'pair64': (64,256,64,4,2,True),
    'pair128': (128,128,64,4,2,True),
    'pair256': (256,128,64,8,2,True),
    'pair1': (128,256,64,8,1,True),
    'pairk': (64,128,128,4,2,True),
}


@triton.jit
def expand(A,B,SA,SB,C,POS,F,T,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,ROT:tl.constexpr,
           ORDER:tl.constexpr=0,LOAD:tl.constexpr=0):
    pid = tl.program_id(0)
    m = (pid % tl.cdiv(T,BM)) * BM + tl.arange(0,BM)
    start = (pid // tl.cdiv(T,BM)) * BN
    n = start + tl.arange(0,BN)
    k = tl.arange(0,BK)
    acc = tl.full((BM,BN),0,tl.int32)
    for i in range(1280//BK):
        a = tl.load(A+(m[:,None]%T)*1280+i*BK+k[None,:])
        b = tl.load(B+n[None,:]*1280+i*BK+k[:,None])
        acc = tl.dot(a,b,acc,out_dtype=tl.int32)
    sx = tl.load(SA+m,m<T,0.)
    sw = tl.load(SB+n)
    if ORDER == 1:
        z = ((acc.to(tl.float32)*sw[None,:])*sx[:,None]).to(tl.bfloat16)
    elif ORDER == 2:
        z = (acc.to(tl.float32)*(sx[:,None]*sw[None,:])).to(tl.bfloat16)
    else:
        z = ((acc.to(tl.float32)*sx[:,None])*sw[None,:]).to(tl.bfloat16)
    if ROT:
        if (start+BN)%512 == 0:
            pos = tl.load(POS+m,m<T,0)
            d = tl.arange(0,BN)
            v = z.to(tl.float32)
            phase = F+pos[:,None]*64+((d%64)//2*2)[None,:]
            if LOAD == 1:
                cs = tl.load(phase,(d>=BN-64)[None,:],0.)
                sn = tl.load(phase+1,(d>=BN-64)[None,:],0.)
            elif LOAD == 2:
                freq = tl.load(F+pos[:,None]*64+(d%64)[None,:],(d>=BN-64)[None,:],0.)
                c,s = tl.split(tl.reshape(freq,(BM,BN//2,2)))
                cs = tl.reshape(tl.join(c,c),(BM,BN))
                sn = tl.reshape(tl.join(s,s),(BM,BN))
            else:
                cs = tl.load(phase)
                sn = tl.load(phase+1)
            y = tl.where((d%2==0)[None,:], v*sn, -v*sn)
            rot = tl.reshape(tl.flip(tl.reshape(y,(BM,BN//2,2)),2),(BM,BN))
            z = tl.where((d>=BN-64)[None,:], (v*cs+rot).to(tl.bfloat16), z)
    tl.store(C+m[:,None]*32768+n[None,:],z,m[:,None]<T)


def test(a,b,sa,sb,positions,table,ops):
    from sglang.kernels.ops.attention.dsv4 import fused_rope_inplace
    t = len(a)
    if t in tested:
        return
    tested.add(t)
    def run(name):
        if name == 'vendor' or name.startswith('direct_'):
            return direct(a,b,sa,sb,positions,table,ops,name)
        if name=='parent':
            z=ops.blaslt_scaled_mm(a,b,scale_a=sa,scale_b=sb,out_dtype=torch.bfloat16,bias=None)
            rot=False
        else:
            bm,bn,bk,waves,stages,rot=configs[name]
            z=torch.empty((t,32768),device=a.device,dtype=torch.bfloat16)
            expand[(triton.cdiv(t,bm)*(32768//bn),)](a,b,sa,sb,z,positions,torch.view_as_real(table),t,
                bm,bn,bk,rot,2 if name.startswith('pair') else {"weight":1,"scales":2,"masked":2}.get(name,0),
                2 if name.startswith('pair') else int(name=="masked"),num_warps=waves,num_stages=stages)
        if not rot:
            fused_rope_inplace(z.view(t,64,512)[...,-64:],None,table,positions=positions)
        return z
    ref=run('parent')
    for name in screen.split(','):
        try:
            out=run(name)
            count=int((out!=ref).sum())
            delta=float((out-ref).abs().max())
            ms=measure(lambda:run(name))
            print(f"R2Q {torch.distributed.get_rank()} {t} {name} {count} {delta} {ms}",flush=True)
        except Exception as e:
            print(f"QERR {name} {str(e)[-300:]}",flush=True)

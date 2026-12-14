"""Synthetic sanity checks on one gfx936, never included in CP8 results."""
import ctypes as ct
from pathlib import Path
import torch
import os

failures=[]


def function(path,symbol,p,i):
    fn=getattr(ct.CDLL(str(path)),symbol)
    fn.argtypes=[ct.c_void_p]*p+[ct.c_int]*i+[ct.c_void_p]
    fn.restype=ct.c_int
    return fn


def invoke(fn, tensors, ints):
    rc=fn(*[x.data_ptr() if x is not None else None for x in tensors],
          *ints,torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(rc)


def scores(m,n):
    q=torch.randn((m,32,128),device="cuda",dtype=torch.bfloat16)
    w=torch.rand((m,32),device="cuda")
    k=torch.randint(0,256,(n,64),dtype=torch.uint8,device="cuda")
    scale=torch.randint(118,129,(n,4),dtype=torch.uint8,device="cuda").view(torch.int32)
    start=torch.arange(m,dtype=torch.int32,device="cuda")%9
    end=(n-torch.arange(m,dtype=torch.int32,device="cuda")*3).clamp_min(0)
    width=(n+3)//4*4
    ref=torch.empty((m,width),device="cuda")
    params=[q,k,scale,w,start,end]
    base=function("../replay-bundle/repo/runtime/standalone/dg-three/score.so","dg_hist_score",7,5)
    invoke(base,params+[ref],[m,n,width,1,0])
    for name in os.getenv("CP8_R7_LIBS","linear,static,pair").split(","):
        fn=function(f"build/libr7_{name}.so","dg_hist_score",7,5)
        for mode in [0,1]:
            out=torch.full_like(ref,float("nan"))
            invoke(fn,params+[out],[m,n,width,2,mode])
            diff=int((out.view(torch.int32)!=ref.view(torch.int32)).sum())
            if diff:
                failures.append(("score", m, n, name, mode, diff))
            print("SCORE",m,n,name,mode,diff,ref.numel(),float(ref.isfinite().float().mean()))


def project(m,qb):
    k,n,g=(1280,32768,1) if qb else (4096,8192,8)
    a=torch.randint(-16,16,(m,g,k),device="cuda",dtype=torch.int8)
    b=torch.randint(-16,16,(g,n//g,k),device="cuda",dtype=torch.int8)
    sx=torch.rand((m,g,1),device="cuda")
    sw=torch.rand((g,n//g),device="cuda")
    # All integer partial sums are exactly representable as FP32.
    dot=torch.bmm(a.transpose(0,1).float(),b.transpose(1,2).float()).transpose(0,1)
    ref=(dot*(sx*sw) if qb else (dot*sx)*sw).bfloat16().reshape(m,n)
    pos=table=None
    if qb:
        pos=torch.arange(m,device="cuda")
        table=torch.randn((m,32,2),device="cuda")
        z=ref.view(m,64,512)[:,:,-64:].view(m,64,32,2)
        v=z.float()
        other=v.flip(-1)
        other[...,0].neg_()
        z.copy_(torch.addcmul(other*table[:,None,:,1:],v,table[:,None,:,:1]))
    fn=function("build/libr7_proj.so","cp8_projection",7,3)
    for cfg in range(5):
        out=torch.full_like(ref,float("nan"))
        invoke(fn,[a,b,sx,sw,out,pos,table],[m,int(qb),cfg])
        error=out.view(torch.int16)!=ref.view(torch.int16)
        if error.any():
            failures.append(("projection",m,qb,cfg,int(error.sum())))
        print("PROJ",m,qb,cfg,int(error.sum()),int(error.view(m,-1,512)[:,:,:448].sum()),int(out.isnan().sum()))


if __name__=="__main__":
    print(torch.cuda.get_device_properties(0))
    torch.manual_seed(4242)
    torch.backends.cuda.matmul.allow_tf32=False
    for m,n in [(67,515),(256,4096)]:
        scores(m,n)
    for m in [257,2048]:
        for qb in [True,False]:
            project(m,qb)
    if failures:
        raise RuntimeError(failures)

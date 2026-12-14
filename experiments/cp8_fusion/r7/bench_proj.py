"""Use the R6 descriptors on synthetic inputs, interleave with HIP trials."""
import os
from pathlib import Path
from statistics import median
import sys
from smoke import function,invoke
import torch
import triton

sys.path.insert(0,str(Path("s4b-attention-8rank/python").resolve()))
import cp8_fusion
import cp8_query


def test(m,qb):
    k,n,g=(1280,32768,1) if qb else (4096,8192,8)
    a=torch.randint(-127,128,(m,g,k),device="cuda",dtype=torch.int8)
    w=torch.randint(-127,128,(n,k),device="cuda",dtype=torch.int8)
    sx=torch.rand((m,g),device="cuda")
    sw=torch.rand((n,),device="cuda")
    ref=torch.empty((m,n),device="cuda",dtype=torch.bfloat16)
    out=torch.empty_like(ref)
    pos=torch.arange(m,device="cuda")
    table=torch.randn((m,32,2),device="cuda")
    def control():
        if qb:
            bm,bn=(256,128) if m>=3072 else (128,256)
            cp8_query.expand[(triton.cdiv(m,bm)*(n//bn),)](a,w,sx,sw,ref,pos,table,m,bm,bn,64,
                                                   True,2,2,num_warps=8,num_stages=2)
        else:
            cp8_fusion.grouped_mm[(triton.cdiv(m,128)*8,8)](a,w,ref,sx,sw,m,128,128,128,
                                                   True,num_warps=8,num_stages=2)
    name=os.getenv("R7_PROJ_LIB","proj")
    fn=function(f"build/libr7_{name}.so","cp8_projection",7,3)
    configs="0,1,2,3,4"
    if name in ("swz","direct","wide","dw"):
        configs=",".join(str(10*s+i) for s in range(3) for i in range(5 if name=="dw" else 7))
    for config in map(int,os.getenv("R7_CONFIGS",configs).split(",")):
        def trial():
            invoke(fn,[a,w,sx,sw,out,pos,table],[m,int(qb),config])
        for i in range(4):
            control()
            trial()
        diff=(out.view(torch.int16)!=ref.view(torch.int16)).reshape(m,-1,512)
        mismatch=int(diff.sum())
        regular=int(diff[:,:,:448].sum())
        times={control:[],trial:[]}
        for i in range(13):
            for op in ((trial,control) if i%2 else (control,trial)):
                s,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                s.record()
                op()
                e.record()
                times[op].append((s,e))
        torch.cuda.synchronize()
        b,c=(median(s.elapsed_time(e) for s,e in times[op]) for op in (control,trial))
        print("MMPAIR",m,"qb" if qb else "oa",name,config,mismatch,regular,
              round(b,6),round(c,6),round(100*(1-c/b),2))


if __name__=="__main__":
    torch.manual_seed(4242)
    for t in (4096,3828,2049):
        for qb in (True,False):
            test(t,qb)

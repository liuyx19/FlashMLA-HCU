"""Isolate allocation effects in WqB, WoA and requantization. Single GPU only."""
import sys
from pathlib import Path
from statistics import median
import time
import torch
import triton

sys.path.insert(0,str(Path("s4b-attention-8rank/python").resolve()))
import cp8_fusion
import cp8_query
import cp8_r7


def benchmark(t):
    device=torch.device("cuda",torch.cuda.current_device())
    def quant(rows,k):
        return (torch.randint(-127,128,(rows,k),dtype=torch.int8,device=device),
                torch.rand(rows,dtype=torch.float32,device=device))
    a,sa=quant(t,1280)
    b,sb=quant(32768,1280)
    x,sx=quant(t*8,4096)
    w,sw=quant(8192,4096)
    pos=torch.arange(t,device=device)
    freq=torch.randn((t,32,2),device=device)
    bm,bn,bk=(256,128,64) if t>=3072 else (128,256,64) if t>=2048 else (128,128,128)
    block=(triton.cdiv(t,bm)*(32768//bn),)
    grouped=(triton.cdiv(t,128)*8,8)

    def run(label):
        cp8_r7.begin(label)
        q=cp8_r7.empty("query",(t,32768),device,torch.bfloat16)
        cp8_query.expand[block](a,b,sa,sb,q,pos,freq,t,bm,bn,bk,True,2,2,num_warps=8,num_stages=2)
        z=cp8_r7.empty("group",(t,8192),device,torch.bfloat16)
        cp8_fusion.grouped_mm[grouped](x,w,z,sx,sw,t,128,128,128,True,num_warps=8,num_stages=2)
        ints=cp8_r7.empty("wo",(t,8192),device,torch.int8)
        scales=cp8_r7.empty("woscale",(t,1),device,torch.float32)
        cp8_fusion.requant_bf16[(t,)](z,ints,scales,num_warps=8,num_stages=1,enable_fp_fusion=False)
        return q,z,ints,scales

    for i in range(2):
        a.random_(-127,128)
        x.random_(-127,128)
        for v in cp8_r7.workspace.values():
            v.zero_()
        assert all(torch.equal(a0,b0) for a0,b0 in zip(run("r6final"),run("r7")))
    labels=("r6final","r7")
    for clear in (False,True):
        timings={s:[] for s in labels}
        wall={s:[] for s in labels}
        for i in range(17):
            for label in labels[::(-1 if i%2 else 1)]:
                if clear:
                    torch.cuda.empty_cache()
                start=torch.cuda.Event(enable_timing=True)
                end=torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                start.record()
                tic=time.perf_counter()
                result=run(label)
                end.record()
                end.synchronize()
                wall[label].append((time.perf_counter()-tic)*1e3)
                timings[label].append(start.elapsed_time(end))
                del result
        base,trial,wb,wc=(round(median(group[label][4:]),6) for group in (timings,wall) for label in labels)
        print("CACHE",t,int(clear),base,trial,wb,wc,round(100*(1-trial/base),3))
    cp8_r7.workspace.clear()


if __name__=="__main__":
    torch.manual_seed(4242)
    cp8_r7.options["CP8_R7_REUSE"]="1"
    for t in (4096,2049,1024):
        benchmark(t)

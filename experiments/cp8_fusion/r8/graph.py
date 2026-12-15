"""Synthetic three-stage subgraph, stable weights, fresh activations on every call."""
from statistics import median
import torch
import cp8_fusion as af
import cp8_tune as tune
from cp8_r6 import fast


def test(t):
    def ints(*shape):
        return torch.randint(-127,128,shape,device="cuda",dtype=torch.int8)
    def scales(*shape):
        return torch.rand(shape,device="cuda")/32
    w,sw=ints(8192,4096),scales(8192)
    v,sv=ints(5120,8192),scales(5120)
    src=[(ints(t,8,4096),scales(t,8)) for _ in range(5)]
    x,sx=ints(t,8,4096),scales(t,8)
    z=torch.empty((t,8192),device="cuda",dtype=torch.bfloat16)
    q,s=ints(t,8192),scales(t)
    out=z.new_empty((t,5120))
    def eager():
        fast(af.grouped_mm,(8,8),(x,w,z,sx,sw,t,16,128,64,True),5,num_warps=4,num_stages=2)
        fast(af.requant_bf16,(t,),(z,q,s),3,num_warps=8,num_stages=1,enable_fp_fusion=False)
        fast(tune.linear,(40,),(q,v, s,sv,out,t,5120,8192,16,128,128,0,0),
             5,num_warps=4,num_stages=2)
    def refresh(i):
        x.copy_(src[i][0])
        sx.copy_(src[i][1])
    for _ in range(8):
        eager()
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        eager()
    for i in range(5):
        refresh(i)
        eager()
        refs = [b.clone() for b in (z,q,s,out)]
        refresh((i+1)%5)
        graph.replay()
        refresh(i)
        graph.replay()
        assert all(torch.equal(b.view(torch.uint8),r.view(torch.uint8))
                   for b,r in zip((z,q,s,out),refs))
    for copy in [True,False]:
        times=[[],[]]
        for r in range(31):
            for j in [r%2,1-r%2]:
                f=(eager,graph.replay)[j]
                a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                if not copy:
                    refresh(r%5)
                a.record()
                if copy:
                    refresh(r%5)
                f()
                b.record()
                b.synchronize()
                times[j].append(a.elapsed_time(b))
        print("GRAPH",t,int(copy),*[round(median(row),6) for row in times])


torch.manual_seed(82)
with torch.cuda.stream(torch.cuda.Stream()):
    for t in [16,1,3,8]:
        test(t)

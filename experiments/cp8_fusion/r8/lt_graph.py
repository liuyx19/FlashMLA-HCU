"""Charge every replay for copying all current GEMM operands, including weights."""
from statistics import median
from time import perf_counter
import torch
import cp8_query
from lightop._lmslim_native.quantize import quant_ops


def benchmark(t):
    n,k=32768,1280
    def operands():
        return [torch.randint(-127,128,(i,k),device="cuda",dtype=torch.int8) for i in (t,n)]+[
            torch.rand((i,1),device="cuda")/128 for i in (t,n)]
    tests=[(operands(),torch.randperm(t,device="cuda"),torch.randn(t,32,2,device="cuda"))
           for _ in range(4)]
    tests[0][0][0][::3].zero_()
    tests[1][0][1][::2].zero_()
    stage=operands()

    def gemm(src):
        flag,out=quant_ops.hipblaslt_w8a8_gemm(*src,t,n,k,"NT",torch.bfloat16)
        assert flag and out.shape==(t,n) and out.dtype==torch.bfloat16
        return out

    def rotate(out,p,table):
        cp8_query.rotary[(t,4)](out,p,table,16,num_warps=4,num_stages=1,enable_fp_fusion=False)
        return out

    def eager(inputs,p,table):
        return rotate(gemm(inputs),p,table)

    for _ in range(6):
        eager(*tests[0])
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        fixed=gemm(stage)

    def replay(inputs,p,table):
        for dst,src in zip(stage,inputs):
            dst.copy_(src)
        graph.replay()
        return rotate(fixed,p,table)

    def batch(inputs,p,table):
        torch._foreach_copy_(stage,inputs)
        graph.replay()
        return rotate(fixed,p,table)

    for args in tests+tests[::-1]:
        ref=eager(*args)
        for candidate in (replay,batch):
            got=candidate(*args)
            assert torch.equal(ref.view(torch.int16),got.view(torch.int16))
    events=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    events[0].record()
    events[1].record()
    torch.cuda.synchronize()
    # Each path receives every input. Rotate order to avoid favoring either arm.
    fns=[eager,replay,batch]
    sample=[([],[]) for f in fns]
    for i in range(36):
        for j in range(3):
            arm=(j+i)%3
            args=tests[i%len(tests)]
            events[0].record()
            start=perf_counter()
            result=fns[arm](*args)
            host=(perf_counter()-start)*1e6
            events[1].record()
            events[1].synchronize()
            sample[arm][0].append(events[0].elapsed_time(events[1]))
            sample[arm][1].append(host)
            del result
    size=sum(q.numel()*q.element_size() for q in stage)
    for fn,(ms,us) in zip(fns,sample):
        print("LTGRAPH",t,fn.__name__,len(ms),16,size,
              round(median(ms),6),round(median(us),3),flush=True)


if __name__=="__main__":
    torch.manual_seed(936)
    with torch.cuda.stream(torch.cuda.Stream()):
        for rows in (4096,3962,3828,3072):
            benchmark(rows)

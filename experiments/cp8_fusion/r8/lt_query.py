"""Compare two INT8 library epilogues and a separate BF16 RoPE against R7."""
import torch
import triton
import cp8_query
from lightop._lmslim_native.quantize import quant_ops
from test_compact import measure


def trial(m):
    k,n=1280,32768
    a,w=[torch.randint(-127,128,(i,k),device="cuda",dtype=torch.int8) for i in (m,n)]
    sx,sw=[torch.rand((i,1),device="cuda")/128 for i in (m,n)]
    p=torch.randperm(m,device="cuda")
    table=torch.randn((m,32,2),device="cuda")
    bm,bn,bk=(256,128,64) if m>=3072 else ((128,256,64) if m>1025 else (128,128,128))
    def control():
        result=torch.empty((m,n),dtype=torch.bfloat16,device="cuda")
        cp8_query.expand[(triton.cdiv(m,bm)*(n//bn),)](a,w,sx,sw,result,p,table,m,
                    bm,bn,bk,True,2,2,num_warps=8,num_stages=2)
        return result
    ref=control()
    parent=measure(control)
    for api in ("hipblaslt_w8a8_gemm","hipblaslt_w8a8_channelwise_gemm"):
        fn=getattr(quant_ops,api)
        def linear():
            flag,out=fn(a,w,sx,sw,m,n,k,"NT",torch.bfloat16)
            assert flag and out.shape==ref.shape and out.dtype==ref.dtype
            return out
        def run():
            out=linear()
            cp8_query.rotary[(m,4)](out,p,table,16,num_warps=4,num_stages=1,enable_fp_fusion=False)
            return out
        try:
            out=run()
            diff=out.view(torch.int16)!=ref.view(torch.int16)
            bad=int(diff.sum())
            nonrot=int(diff.view(m,64,512)[:,:,:448].sum())
            print("LTQ",m,api,bad,nonrot,parent,measure(linear),measure(run),flush=True)
        except (RuntimeError,AssertionError) as exc:
            print("UNAVAILABLE",api,m,str(exc)[:200],flush=True)


if __name__=="__main__":
    torch.manual_seed(8827)
    for t in (4096,3962,2048,1024,512):
        trial(t)

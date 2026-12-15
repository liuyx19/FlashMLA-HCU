"""Screen gfx936 INT8 plans and include the separate RoPE in candidate cost."""
import ctypes as ct
import torch
import triton
import cp8_query
from test_compact import measure

P,I,S=ct.c_void_p,ct.c_int,ct.c_size_t
api=ct.CDLL("build/libr8_lt_plan.so")
api.r8_lt_open.argtypes=[P,P,I,I,I,S,P,P,I]
api.r8_lt_run.argtypes=[P]*7+[S,I,P,P]
api.r8_lt_close.argtypes=[P]
api.r8_lt_close.restype=None


def trial(m):
    k,n=1280,32768
    a,w=[torch.randint(-127,128,(i,k),device="cuda",dtype=torch.int8) for i in (m,n)]
    sx,sw=[torch.rand((i,1),device="cuda")/128 for i in (m,n)]
    p=torch.randperm(m,device="cuda")
    table=torch.randn((m,32,2),device="cuda")
    bm,bn,bk=(256,128,64) if m>=3072 else ((128,256,64) if m>1025 else (128,128,128))
    ref=torch.empty((m,n),dtype=torch.bfloat16,device="cuda")
    out=torch.empty_like(ref)
    def control():
        cp8_query.expand[(triton.cdiv(m,bm)*(n//bn),)](a,w,sx,sw,ref,p,table,m,
                    bm,bn,bk,True,2,2,num_warps=8,num_stages=2)
    scratch=torch.empty((32<<20,),device="cuda",dtype=torch.uint8)
    ctx=P()
    count=I()
    used=S()
    args=[t.data_ptr() for t in (a,w,sx,sw,out,scratch)]
    stream=torch.cuda.current_stream().cuda_stream
    for mode in (0,1,2):
        rc=api.r8_lt_open(ct.byref(ctx),ct.byref(count),m,n,k,len(scratch),
                          sx.data_ptr(),sw.data_ptr(),mode)
        print("PLANS",m,mode,rc,count.value,flush=True)
        if not rc and count.value and mode!=2:
            break
        if ctx.value:
            api.r8_lt_close(ctx)
    else:
        return
    try:
        for ix in range(count.value):
            def linear():
                return api.r8_lt_run(ctx,*args,len(scratch),ix,ct.byref(used),stream)
            if linear():
                print("INVALID",m,ix)
                continue
            def run():
                assert not linear()
                cp8_query.rotary[(m,4)](out,p,table,16,num_warps=4,num_stages=1,enable_fp_fusion=False)
            parent=measure(control)
            run()
            diff=int((out.view(torch.int16)!=ref.view(torch.int16)).sum())
            print("LTPLAN",m,mode,ix,used.value,diff,parent,measure(linear),measure(run),flush=True)
    finally:
        torch.cuda.synchronize()
        api.r8_lt_close(ctx)


if __name__=="__main__":
    torch.manual_seed(8627)
    for t in (4096,3962,2048,1024):
        trial(t)

from pathlib import Path
import sys
from statistics import median
import torch

sys.path.insert(0,str(Path("s4b-attention-8rank/python").resolve()))
import cp8_r7
import cp8_r7_quant
import cp8_fusion
import lightop.quant.int8 as quant


def compare_requant(m):
    import cp8_r6
    x=torch.randn((m,8192),device="cuda",dtype=torch.bfloat16)
    y=torch.empty_like(x,dtype=torch.int8)
    s=torch.empty((m,1),device=x.device,dtype=torch.float32)
    fn=cp8_r7.library("quant","r7_quant",3,2)
    args=(x.data_ptr(),y.data_ptr(),s.data_ptr(),m,8192,torch.cuda.current_stream().cuda_stream)
    def hip():
        assert fn(*args)==0
    def r6():
        if m<=1025:
            cp8_r6.fast(cp8_fusion.requant_bf16,(m,),(x,y,s),3,num_warps=8,num_stages=1,
                        enable_fp_fusion=False)
        else:
            cp8_fusion.requant_bf16[(m,)](x,y,s,num_warps=8,num_stages=1,enable_fp_fusion=False)
    x[0].zero_()
    x[1].zero_()
    x[1,:7]=torch.tensor([127.,1.5,2.5,0.5,-1.5,-2.5,-0.5],device=x.device)
    r6()
    gold,ref=y.clone(),s.clone()
    y.fill_(-128)
    s.fill_(float('nan'))
    hip()
    assert torch.equal(gold,y) and torch.equal(ref.view(torch.int32),s.view(torch.int32))
    samples=[[],[]]
    for i in range(22):
        for j in (i%2,1-i%2):
            op=(r6,hip)[j]
            a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            for _ in range(12):
                op()
            b.record()
            b.synchronize()
            if i>=3:
                samples[j].append(a.elapsed_time(b)/12)
    print("REQUANT_MS",m,*map(median,samples))


def check(x,hit=True):
    cp8_r7.begin("r7")
    actual,scales=quant.per_token_quant_int8(x)
    assert bool(cp8_r7.hits)==hit
    ref,expected=original(x)
    assert torch.equal(ref,actual), (x.shape,int((ref!=actual).sum()))
    assert torch.equal(scales.view(torch.int32),expected.view(torch.int32)), (
        x.shape,int((scales!=expected).sum()),scales[0].item(),expected[0].item())


if __name__=="__main__":
    torch.manual_seed(777)
    original=quant._per_token_quant_int8_triton
    cp8_r7_quant.install()
    cp8_fusion.audit=False
    for n in (1280,5120,8192):
        for m in (1,3,8,16,512,2049,4096):
            x=torch.randn((m,n),device="cuda",dtype=torch.bfloat16)
            check(x)
            x.zero_()
            check(x)
            x[:,0:9]=torch.tensor([-127.,127.,-1.5,0.5,1.5,-2.5,2.5,0.,-0.],device="cuda")
            check(x)
            x[:,9:11]=torch.tensor([-1.e30,1.e30],device="cuda")
            check(x)
            x.normal_()
            check(x)
        padded=torch.empty((8,n+16),device="cuda",dtype=torch.bfloat16).normal_()
        check(padded[:,:n],False)
        print("QUANT_OK",n)
    for m in (1024,1025,2048,2049,3828,3962,4096):
        compare_requant(m)

from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path("s4b-attention-8rank/python").resolve()))
import cp8_r7
import cp8_r7_quant
import cp8_fusion
import lightop.quant.int8 as quant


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

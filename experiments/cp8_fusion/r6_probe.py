"""Label each input row, then read back the MMAC output row permutation."""
import sys
from pathlib import Path
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"s4b-attention-8rank/python"))
from cp8_r6 import small

device = "cuda"
for m in (16,8,3,1):
    for k in (1280,5120):
        a = torch.zeros((m,k),device=device,dtype=torch.int8)
        a[:,0] = torch.arange(1,m+1,device=device)
        b = torch.ones((16,k),device=device,dtype=torch.int8)
        sx = torch.ones(m,device=device)
        sw = torch.ones(16,device=device)
        for waves in (1,2,4,8):
            z = small(a,b,sx,sw,waves,1)
            print(m,k,waves,z[:,0].int().tolist(),int((z!=z[:,0:1]).sum()),flush=True)
            assert torch.equal(z,a[:,0:1].expand(-1,16).bfloat16())

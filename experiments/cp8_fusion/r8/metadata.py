"""Standalone C2 page expansion, including empty local shards and page holes."""
import sys
from pathlib import Path

sys.path.insert(0,str(Path("build/r8meta/s4b-attention-8rank/python").resolve()))
import torch
from cp8_r8_metadata import expand_pages
from test_compact import measure

torch.manual_seed(1811)
for n in (1,127,8192,65000,131072,262144):
    for page in (64,128):
        for valid in (0,1):
            for dtype in (torch.int32,torch.int64):
                table=torch.randint(-1,4100,(4,(n+page-1)//page*2),device="cuda",dtype=dtype)[:,::2]
                table[2,0]=-1
                first=torch.tensor([2],dtype=torch.int32,device="cuda")
                rows=torch.tensor([valid],dtype=torch.int32,device="cuda")
                base=torch.tensor([171],dtype=torch.int32,device="cuda")
                out=torch.empty(n+2,dtype=torch.int32,device="cuda")
                t=torch.arange(n,device="cuda")
                expected=(table[2,t//page]*page+t%page).clamp_min(0).int()*valid
                def run():
                    expand_pages[((n+255)//256,)](table,rows,first,base,out,n,4,*table.stride(),page,num_warps=4)
                run()
                assert torch.equal(out[:n],expected) and out[-2:].tolist()==[0,171+n]
                print("C2META",n,page,valid,table.element_size(),measure(run),flush=True)

"""Compare writes to the same full-capacity C2 layout on selected rows."""
import torch
from lightop.kvcache import dsv4_dequantize_sparse_topk_out as sparse
from lightop.dsv4_prefill import dequantize_k_cache_paged_hcu as dense
from test_compact import measure


def check(n,page,shuffled,fnuz):
    pages=(n+page-1)//page
    m=4096
    buf=torch.empty((pages,page*584),dtype=torch.uint8,device="cuda").random_(1,111)
    buf[:,page*576:].random_(117,132)
    token=torch.arange(n,dtype=torch.int32,device="cuda")
    if shuffled:
        physical=torch.randperm(pages,dtype=torch.int32,device="cuda")
        token=physical[token//page]*page+token%page
    full=torch.empty((n,1,512),device="cuda",dtype=torch.bfloat16)
    partial=torch.empty_like(full)
    def all_rows():
        dense(buf,token,full,page,fnuz)
    all_rows()
    total_ms=measure(all_rows)
    indices=torch.empty((m,640),dtype=torch.int32,device="cuda")
    lengths=indices.new_full((m,),640)
    indices[:,512:]=torch.arange(128,device="cuda")+n
    for denom in (32,4,1):
        unique=n//denom
        indices[:,:512]=torch.arange(m*512,device="cuda").view(m,-1)%unique
        reference=indices.clone()
        partial.view(torch.int16).fill_(-1)
        def chosen():
            return sparse(buf,token,indices,lengths,partial,512,page,fp8_fnuz=fnuz)
        count=chosen()
        assert count.item()==unique and torch.equal(indices,reference)
        unequal=int((full[:unique].view(torch.int16)!=partial[:unique].view(torch.int16)).sum())
        print("UNION",n,page,int(shuffled),int(fnuz),unique,unequal,measure(chosen),total_ms,flush=True)
        assert not unequal
        assert torch.equal(indices,reference)


torch.manual_seed(282)
for n in (65000,65536,130000,131072,262144):
    for shuffle in (False,True):
        for fnuz in (False,True):
            check(n,128,shuffle,fnuz)

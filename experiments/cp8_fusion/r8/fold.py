"""Verify all coalescing predicates without requiring PG initialization."""
import torch
from smoke import function, invoke
from test_compact import measure
check=function("build/libr8_fold.so","r8_check_slots",6,3)


def case(n,pool,dtype):
    device="cuda"
    pages=torch.randperm(pool,dtype=torch.int32,device=device)[:(n+127)//128]
    offsets=torch.arange(n,device=device,dtype=torch.int32)
    ids=pages[offsets>>7]*128+(offsets&127)
    out=torch.empty_like(ids)
    scratch=ids.new_empty(pool)
    status=ids.new_empty(1)
    for trial in ("valid","wrong","offset","duplicate","negative","outside"):
        table=pages.clone()
        if trial=="duplicate":
            table[-1]=table[0]
        if trial=="negative":
            table[-1]=-1
        if trial=="outside":
            table[-1]=pool
        read=table[offsets>>7]*128+(offsets&127)
        slots=read.to(dtype).clone()
        if trial=="wrong":
            slots[n//2]-=1
        if trial=="offset":
            slots[1]+=1
            read[1]+=1
        def run():
            status.fill_(8)
            invoke(check,[slots,read,table,out,scratch,status],[n,slots.element_size(),pool])
        run()
        assert torch.equal(offsets,out)
        assert status.item()==(8 if trial=="valid" else 1032)
        print("FOLD",n,pool,slots.element_size(),trial,status.item(),measure(run),flush=True)


torch.manual_seed(931)
for width in (32768,65000,65536,130000,131072,262144):
    for dtype in (torch.int32,torch.int64):
        case(width,2522,dtype)

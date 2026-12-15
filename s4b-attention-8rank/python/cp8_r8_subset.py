"""Gather the requested rows only, without changing LightOp's tie resolution."""
import torch
import cp8_r8 as r8


def repair(inputs,subset,out,native,score):
    q,k=inputs[:2]
    m,n,count=len(q),len(k),len(subset)
    assert 1<=count<=32 and q.is_contiguous() and out.is_contiguous()
    stream=torch.cuda.current_stream(q.device).cuda_stream
    launch=r8.library("subset","r8_score_rows",11,3)
    put=r8.library("subset","r8_put_rows",3,1)
    work=torch.empty(count*8320,device=q.device,dtype=torch.uint8)
    dense=torch.empty((count,n),device=q.device,dtype=torch.float32)
    limits=subset.new_empty((2,count))
    fixed=subset.new_empty((count,512))
    rc=launch(*[v.data_ptr() for v in (*inputs,subset,work,dense,limits)],
              score,m,n,count,stream)
    if rc:
        raise RuntimeError(("R8 score rows",rc))
    native(dense,limits[1],out_offsets=limits[0],out_indices=fixed)
    rc=put(fixed.data_ptr(),subset.data_ptr(),out.data_ptr(),count,stream)
    if rc:
        raise RuntimeError(("R8 write rows",rc))
    r8.hits.append("native_repair")

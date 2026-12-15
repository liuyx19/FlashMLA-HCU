"""Short native Top-K repair for one unsplit score band."""
import torch
from test_compact import inputs,original,measure
from lightop import topk_transform_ragged_v2 as native
import cp8_r8_subset


def check(n):
    m=128
    data=inputs(m,n)
    stream=torch.cuda.current_stream().cuda_stream
    for ties in (0,1):
        if ties:
            data[3].zero_()
        for count in (1,2,3,5,16,32):
            selected=torch.randperm(m,device="cuda",dtype=torch.int32)[:count]
            base=torch.full((m,512),-1,dtype=torch.int32,device="cuda")
            out=base.clone()
            def old():
                q,w,low,high=[x.index_select(0,selected) for x in
                              (data[0],data[3],data[4],data[5])]
                dense=torch.empty((count,n),device="cuda")
                rc=original(*[x.data_ptr() for x in (q,data[1],data[2],w,low,high,dense)],
                            count,n,n,1,1,stream)
                if rc:
                    raise RuntimeError(rc)
                picks=base.new_empty((count,512))
                native(dense,high,out_offsets=low,out_indices=picks)
                base.index_copy_(0,selected.long(),picks)
            def new():
                cp8_r8_subset.repair(data,selected,out,native,original)
            old()
            ref=base.sort(1).values
            old()
            new()
            diff=int((ref!=base.sort(1).values).sum())
            bad=int((ref!=out.sort(1).values).sum())
            print("SUBSET",n,ties,count,diff,bad,measure(old),measure(new),flush=True)
            assert not diff and not bad


torch.manual_seed(379)
for width in (32768,65000,65536):
    check(width)

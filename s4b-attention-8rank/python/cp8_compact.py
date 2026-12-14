"""Bounded exact score screening. All rejected bands must use the dense path."""
import torch


def select(q, k, sf, weights, start, stop, prefix_score, compact, splits, mode, first, cap,
           diagnostic=False, marks=None, selector=None, lengths=None):
    device=q.device
    m,n=len(q),len(k)
    prefix=torch.empty((m,first),dtype=torch.float32,device=device)
    ptrs=[x.data_ptr() for x in (q,k,sf,weights,start,stop)]
    stream=torch.cuda.current_stream(device).cuda_stream
    rc=prefix_score(*ptrs,prefix.data_ptr(),m,first,first,min(m//32,32),1,stream)
    if rc:
        raise RuntimeError(("R7 prefix",rc))
    if marks is not None:
        marks[0].record()
    limit=torch.empty((m,),dtype=torch.float32,device=device)
    values=torch.empty((m,cap),dtype=torch.float32,device=device)
    if selector is None or diagnostic:
        values.fill_(-torch.inf)
    ids=torch.empty_like(values,dtype=torch.int32)
    counts=torch.empty((m,),dtype=torch.int32,device=device)
    status=torch.zeros(1,dtype=torch.int32,device=device)
    if lengths is not None:
        status.bitwise_or_((lengths!=stop).any().int()<<5)
    rc=compact(*ptrs,*[x.data_ptr() for x in (prefix,limit,values,ids,counts,status)],
               m,n,first,cap,splits,mode,stream)
    if rc:
        raise RuntimeError(("R7 compact",rc))
    if marks is not None:
        marks[1].record()
    if selector is not None:
        chosen=torch.empty((m,512),device=device,dtype=torch.int32)
        rc=selector(*[x.data_ptr() for x in (values,ids,counts,chosen,status)],m,cap,stream)
        if rc:
            raise RuntimeError(("R7 select",rc))
        if marks is not None:
            marks[2].record()
        reason=int(status[0])
        if reason:
            chosen=None
    else:
        best,ix=values.topk(513,dim=1,sorted=True)
        if marks is not None:
            marks[2].record()
        bad=(best[:,511]==best[:,512]) | (counts<512)
        reason=int(status[0] | (bad.any().int()<<3))
        chosen=None if reason else ids.gather(1,ix[:,:512])
    if diagnostic:
        return chosen,reason,counts,values,ids,limit
    return chosen,reason

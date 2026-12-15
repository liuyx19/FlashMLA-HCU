"""Bounded exact score screening. All rejected bands must use the dense path."""
import torch


def repair_rows(inputs, rows, chosen, score, m19):
    """Reproduce both dense values and M19 tie decisions on the queued rows."""
    q,k,sf,weights,start,stop=inputs
    m,n=len(rows),len(k)
    qr,w,ks,ke=[x.index_select(0,rows) for x in (q,weights,start,stop)]
    logits=torch.empty((m,n),device=q.device,dtype=torch.float32)
    selection=torch.empty((m,512),device=q.device,dtype=torch.int32)
    stream=torch.cuda.current_stream(q.device).cuda_stream
    rc=score(*[x.data_ptr() for x in (qr,k,sf,w,ks,ke,logits)],m,n,n,1,1,stream)
    if rc:
        raise RuntimeError(("R7 repair score",rc))
    rc=m19(logits.data_ptr(),ke.data_ptr(),ks.data_ptr(),selection.data_ptr(),
           None,m,n,stream)
    if rc:
        raise RuntimeError(("R7 repair M19",rc))
    chosen.index_copy_(0,rows.long(),selection)


def select(q, k, sf, weights, start, stop, prefix_score, compact, splits, mode, first, cap,
           diagnostic=False, marks=None, selector=None, lengths=None, repair=None, hits=None,
           buffers=None, defer=None):
    device=q.device
    m,n=len(q),len(k)
    if buffers is None:
        prefix=torch.empty((m,first),dtype=torch.float32,device=device)
    else:
        prefix,values,ids=buffers
    ptrs=[x.data_ptr() for x in (q,k,sf,weights,start,stop)]
    stream=torch.cuda.current_stream(device).cuda_stream
    rc=prefix_score(*ptrs,prefix.data_ptr(),m,first,first,min(m//32,32),1,stream)
    if rc:
        raise RuntimeError(("R7 prefix",rc))
    if marks is not None:
        marks[0].record()
    limit=torch.empty((m,),dtype=torch.float32,device=device)
    if buffers is None:
        values=torch.empty((m,cap),dtype=torch.float32,device=device)
    if selector is None or diagnostic:
        values.fill_(-torch.inf)
    if buffers is None:
        ids=torch.empty_like(values,dtype=torch.int32)
    counts=torch.empty((m,),dtype=torch.int32,device=device)
    status=torch.zeros(m+2 if repair is not None else 1,dtype=torch.int32,device=device)
    if lengths is not None:
        status[:1].bitwise_or_((lengths!=stop).any().int()<<5)
    rc=compact(*ptrs,*[x.data_ptr() for x in (prefix,limit,values,ids,counts,status)],
               m,n,first,cap,splits,mode,stream)
    if rc:
        raise RuntimeError(("R7 compact",rc))
    if marks is not None:
        marks[1].record()
    if selector is not None:
        chosen=torch.empty((m,512),device=device,dtype=torch.int32)
        if defer is not None:
            return defer(selector,values,ids,counts,chosen,status,cap)
        rc=selector(*[x.data_ptr() for x in (values,ids,counts,chosen,status)],m,cap,stream)
        if rc:
            raise RuntimeError(("R7 select",rc))
        if marks is not None:
            marks[2].record()
        if repair is None:
            reason=int(status[0])
        else:
            reason,count=status[:2].tolist()
            if reason==8 and 0<count<=32:
                repair_rows((q,k,sf,weights,start,stop),status[2:2+count],
                            chosen,prefix_score,repair)
                if hits is not None:
                    hits.append("repair_"+str(count))
                reason=0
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

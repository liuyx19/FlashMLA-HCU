"""Schedule DG score shards for long CP8 contexts."""
import torch
import cp8_attention

# (query rows, K rows, score width) -> (Q shards, contiguous assignment).
plans = {
    (1024,262144,262144): (8,1),
    (2048,131072,131072): (8,0),
    (4096,65536,65536): (16,0),
    (4096,32768,32768): (32,1),
    (4096,16384,16384): (32,1),
}


def wrap(original, dg, spec):
    def dispatch(native,scratch,q,kv,weights,start,stop,width,**options):
        def parent():
            return original(native,scratch,q,kv,weights,start,stop,width,**options)
        qr = q[0]
        m,kl = len(qr),len(kv[0])
        key = m,kl,width
        if (key not in plans or
                m < 512 or kl < 8192 or options.get("candidate_blocks") is not None or
                qr.shape[1:]!=(32,128) or q[1] is not None or kv[0].shape!=(kl,64) or
                qr.dtype!=torch.bfloat16 or kv[0].dtype not in (torch.int8,torch.uint8)
                or kv[1].dtype!=torch.int32 or weights.dtype!=torch.float32 or start.dtype!=torch.int32
                or stop.dtype!=torch.int32 or weights.shape!=(m,32) or start.shape!=(m,)
                or stop.shape!=(m,) or kv[1].shape!=(kl,) or width%4 or
                not all(v.is_contiguous() and v.device==qr.device for v in (qr,*kv,weights,start,stop))
                or torch.cuda.is_current_stream_capturing()):
            return parent()
        f = dg.function(spec["dir"]+"/score.so",spec["hash"]["score.so"],"dg_hist_score")
        stream = torch.cuda.current_stream(qr.device).cuda_stream
        ptr = [v.data_ptr() for v in (qr,*kv,weights,start,stop)]
        if scratch is not None and (not scratch.is_contiguous() or scratch.numel()<m*width
                                    or scratch.device!=qr.device or scratch.dtype!=torch.float32):
            return parent()
        out = (scratch.view(-1)[:m*width].view(m,width)
               if scratch is not None and not cp8_attention.audit
               else torch.empty((m,width),device=qr.device,dtype=torch.float32))
        def run(splits,mode):
            rc = f(*ptr,out.data_ptr(),m,kl,width,splits,mode,stream)
            if rc:
                raise RuntimeError(("R5 score",rc))
            return out
        if cp8_attention.audit:
            ref = parent()
            run(*plans[key])
            if not torch.equal(out.view(torch.int32),ref.view(torch.int32)):
                raise ValueError(("score mismatch",key))
        else:
            run(*plans[key])
        return out
    return dispatch

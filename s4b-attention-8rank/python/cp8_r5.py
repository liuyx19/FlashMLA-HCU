"""Measure scheduling of DG-THREE on the actual CP8 score inputs."""
import os
import torch
from cp8_r2 import measure

screen = os.getenv("CP8_SCORE_SCREEN")
seen = set()
hits = 0
enabled = False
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
        global hits
        def parent():
            return original(native,scratch,q,kv,weights,start,stop,width,**options)
        if not screen and not enabled:
            return parent()
        qr = q[0]
        m,kl = len(qr),len(kv[0])
        key = m,kl,width
        if ((not screen and key not in plans) or (screen and key in seen) or
                m < 512 or kl < 8192 or options.get("candidate_blocks") is not None or
                qr.shape[1:]!=(32,128) or q[1] is not None or kv[0].shape!=(kl,64) or
                qr.dtype!=torch.bfloat16 or kv[0].dtype not in (torch.int8,torch.uint8)
                or kv[1].dtype!=torch.int32 or weights.dtype!=torch.float32 or start.dtype!=torch.int32
                or stop.dtype!=torch.int32 or weights.shape!=(m,32) or start.shape!=(m,)
                or stop.shape!=(m,) or kv[1].shape!=(kl,) or width%4 or
                not all(v.is_contiguous() and v.device==qr.device for v in (qr,*kv,weights,start,stop))
                or torch.cuda.is_current_stream_capturing()):
            return parent()
        import cp8_fusion
        f = dg.function(spec["dir"]+"/score.so",spec["hash"]["score.so"],"dg_hist_score")
        stream = torch.cuda.current_stream(qr.device).cuda_stream
        ptr = [v.data_ptr() for v in (qr,*kv,weights,start,stop)]
        if scratch is not None and (not scratch.is_contiguous() or scratch.numel()<m*width
                                    or scratch.device!=qr.device or scratch.dtype!=torch.float32):
            return parent()
        out = (scratch.view(-1)[:m*width].view(m,width)
               if scratch is not None and not screen and not cp8_fusion.audit
               else torch.empty((m,width),device=qr.device,dtype=torch.float32))
        def run(splits,mode):
            rc = f(*ptr,out.data_ptr(),m,kl,width,splits,mode,stream)
            if rc:
                raise RuntimeError(("R5 score",rc))
            return out
        if screen:
            seen.add(key)
            ref = parent()
            base_ms = measure(parent)
            default = 1 << (max(1,min(32,524288//kl)).bit_length()-1)
            for split in sorted({max(1,default//2),default,default*2,default*4}):
                if split > (m+31)//32:
                    continue
                for mode in (0,1,1+64*4):
                    out.fill_(float('-inf'))
                    run(split,mode)
                    match = torch.equal(out.view(torch.int32),ref.view(torch.int32))
                    valid = match or valid_equal(ref,out,start,stop)
                    ms = measure(lambda:run(split,mode))
                    msg = (torch.distributed.get_rank(),m,kl,width,split,mode,match,valid,base_ms,ms)
                    print(f'R5SCORE {msg}',flush=True)
            return parent()
        if cp8_fusion.audit:
            ref = parent()
            run(*plans[key])
            if not torch.equal(out.view(torch.int32),ref.view(torch.int32)):
                raise ValueError(("score mismatch",key))
        else:
            run(*plans[key])
        hits += 1
        return out
    return dispatch


def valid_equal(ref,out,start,stop):
    cols = torch.arange(out.size(1),device=out.device)
    return not bool(((ref.view(torch.int32)!=out.view(torch.int32)) &
                     (cols < (stop-start)[:,None])).any())

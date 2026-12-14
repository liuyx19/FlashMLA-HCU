"""Opt-in CP8 R7 kernels and isolated screening. R6 remains the control."""
import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import torch

from cp8_r2 import measure
import cp8_r5

options = {k: v for k, v in os.environ.items() if k.startswith("CP8_R7_")}
hashes = {}
hits = []
enabled = False
seen = set()
screen = options.get("CP8_R7_SCREEN", "").split(",")
build = Path(__file__).resolve().parents[2] / "build"
workspace = {}
used = set()
reuse = False
band_mode = None


def begin(label):
    global enabled, hits, reuse, band_mode
    enabled = label in ("r7","r7control")
    band_mode = options.get("CP8_R7_BAND") if label=="r7" else None
    hits = []
    reuse = enabled and options.get("CP8_R7_REUSE") == "1"
    used.clear()


def empty(tag, shape, device, dtype):
    """Only for fully overwritten internal tensors in the serialized replay."""
    if not reuse or tag in used:
        return torch.empty(shape,device=device,dtype=dtype)
    used.add(tag)
    out=workspace.get(tag)
    if out is None or out.shape!=shape or out.device!=device or out.dtype!=dtype:
        out=torch.empty(shape,device=device,dtype=dtype)
        workspace[tag]=out
    else:
        hits.append("reuse_"+tag)
    return out


@lru_cache(None)
def library(name, symbol, ptrs, ints):
    path = build / f"libr7_{name}.so"
    hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    fn = getattr(ct.CDLL(str(path)), symbol)
    fn.argtypes = [ct.c_void_p]*ptrs + [ct.c_int]*ints + [ct.c_void_p]
    fn.restype = ct.c_int
    return fn


def install(scores,dg,spec):
    global prefix_score
    if options.get("CP8_R7_QUANT"):
        import cp8_r7_quant
        cp8_r7_quant.install()
    if options.get("CP8_R7_PAGES")=="1":
        import cp8_r7_pages
        cp8_r7_pages.install()
    if options.get("CP8_R7_META")=="1":
        import cp8_r7_meta
        cp8_r7_meta.install()
    if options.get("CP8_R7_COMPACT"):
        prefix_score=dg.function(spec["dir"]+"/score.so",spec["hash"]["score.so"],"dg_hist_score")
        if options.get("CP8_R7_LAZY"):
            original_scope=scores.create_score_scope
            def scope(q,width,step,q_lens_cpu,blocks):
                # A declined band still gets a complete R5 score tensor from
                # cp8_r5.wrap; a successful compact band needs no dense storage.
                # step is a capacity. M19 balances the actual bands below it.
                supported=(len(q)==4096 and width in (262144,131072)) or (
                    options.get("CP8_R7_TAILS")=="1" and len(q)==3828 and width==130000)
                if (enabled and blocks is None and supported and q_lens_cpu
                        and len(q_lens_cpu)==1 and step>0
                        and not torch.cuda.is_current_stream_capturing()):
                    hits.append(f"lazy_scope_{step}")
                    return None
                if (enabled and reuse and options.get("CP8_R7_ARENA")=="1"
                        and blocks is None and q_lens_cpu and len(q_lens_cpu)==1
                        and q_lens_cpu[0]==len(q)==4096 and step>=len(q)
                        and width in (16384,32768,65536) and q.shape[1:]==(32,128)
                        and q.is_cuda and q.dtype==torch.bfloat16
                        and not torch.cuda.is_current_stream_capturing()):
                    hits.append("dense_arena")
                    return empty("score",(len(q),width),q.device,torch.float32)
                return original_scope(q,width,step,q_lens_cpu,blocks)
            scores.create_score_scope=scope
    previous = scores.compute_score

    def score(native, scratch, q, kv, weights, start, stop, width, **kw):
        def parent():
            return previous(native, scratch, q, kv, weights, start, stop, width, **kw)

        if not enabled:
            return parent()
        import cp8_fusion
        qr = q[0]
        m, kl = len(qr), len(kv[0])
        key = m, kl, width
        check = "score" in screen
        choice = options.get("CP8_R7_SCORE")
        if (not check and not choice) or (check and key in seen):
            return parent()
        if (key not in cp8_r5.plans or kw.get("candidate_blocks") is not None
                or qr.shape[1:] != (32,128) or q[1] is not None
                or kv[0].shape != (kl,64) or kv[1].shape != (kl,)
                or qr.dtype != torch.bfloat16 or weights.shape != (m,32)
                or kv[0].dtype not in (torch.int8,torch.uint8) or kv[1].dtype != torch.int32
                or weights.dtype != torch.float32 or start.shape != stop.shape or start.shape != (m,)
                or start.dtype != torch.int32 or stop.dtype != torch.int32
                or not all(t.is_contiguous() and t.device == qr.device for t in (qr,*kv,weights,start,stop))
                or torch.cuda.is_current_stream_capturing()):
            return parent()
        if check or cp8_fusion.audit:
            ref = parent()
            out = torch.empty_like(ref)
        elif scratch is None:
            out = torch.empty((m,width), device=qr.device, dtype=torch.float32)
        else:
            assert scratch.dtype == torch.float32 and scratch.device == qr.device
            out = scratch.view(-1)[:m*width].view(m,width)
        ptrs = [t.data_ptr() for t in (qr,*kv,weights,start,stop,out)]
        stream = torch.cuda.current_stream(qr.device).cuda_stream
        splits, mode = cp8_r5.plans[key]

        def run(name):
            rc = library(name,"dg_hist_score",7,5)(*ptrs,m,kl,width,splits,mode,stream)
            if rc:
                raise RuntimeError(("R7 score",name,rc))
            return out

        def compare():
            return int((out.view(torch.int32) != ref.view(torch.int32)).sum())

        if check:
            seen.add(key)
            rank = torch.distributed.get_rank()
            # R5 audit allocates a fresh reference and repeats the original score.
            # Disable that check for timing only, retaining exactly the same inputs.
            saved = cp8_fusion.audit
            cp8_fusion.audit = False
            try:
                baseline = measure(parent)
                for name in options.get("CP8_R7_LIBS","linear,static,pair").split(","):
                    run(name)
                    delta = compare()
                    ms = measure(lambda:run(name))
                    print(f"R7S {rank} {m} {kl} {name} {delta} {baseline} {ms}", flush=True)
            finally:
                cp8_fusion.audit = saved
            return ref
        run(choice)
        if cp8_fusion.audit:
            delta = compare()
            if delta:
                raise ValueError(("R7 score mismatch",key,choice,delta))
        hits.append("score_"+choice)
        return out
    scores.compute_score = score


def projection(kind, args, reference):
    import cp8_fusion
    a, w, sx, sw, out, pos, table = args
    t = len(a)
    key = kind, t
    cfg = options.get("CP8_R7_"+kind.upper())
    check = "proj" in screen
    if (not check and cfg is None) or (check and key in seen):
        return False
    qb = kind == "qb"
    assert a.dtype == w.dtype == torch.int8 and sx.dtype == sw.dtype == torch.float32
    assert all(x.is_contiguous() and x.device == a.device and x.data_ptr()%16 == 0
               for x in (a,w,sx,sw,out))
    assert w.shape == ((32768,1280) if qb else (8192,4096))
    assert a.numel() == t*(1280 if qb else 32768) and sx.numel() == t*(1 if qb else 8)
    assert sw.numel() == len(w) and out.shape == (t,len(w)) and out.dtype == torch.bfloat16
    if qb:
        assert pos.shape == (t,) and pos.dtype == torch.int64 and pos.is_contiguous()
        assert table.is_contiguous() and table.dtype == torch.float32 and table.shape[1:] == (32,2)
    fn = library("proj","cp8_projection",7,3)
    ptrs = [x.data_ptr() if x is not None else None for x in args]
    stream = torch.cuda.current_stream(a.device).cuda_stream

    def run(index):
        rc = fn(*ptrs,t,int(qb),index,stream)
        if rc:
            raise RuntimeError(("R7 projection",kind,index,rc))

    if check or cp8_fusion.audit:
        reference()
        ref = out.clone()
    if check:
        seen.add(key)
        base = measure(reference)
        for i in range(5):
            out.fill_(float("nan"))
            run(i)
            diff = int((out.view(torch.int16)!=ref.view(torch.int16)).sum())
            ms = measure(lambda:run(i))
            print(f"R7P {torch.distributed.get_rank()} {t} {kind} {i} {diff} {base} {ms}",flush=True)
        out.copy_(ref)
        return True
    run(int(cfg))
    if cp8_fusion.audit and not torch.equal(out.view(torch.int16),ref.view(torch.int16)):
        raise ValueError(("R7 projection mismatch",kind,t,cfg))
    hits.append(kind+"_"+cfg)
    return True


def resident(native,scores,lengths,offsets,out):
    import cp8_fusion
    m,n=scores.shape
    if (n not in (8192,16384,32768) or m not in (2048,4096) or scores.dtype!=torch.float32
            or not scores.is_cuda or not scores.is_contiguous() or out.shape!=(m,512)
            or lengths.shape!=offsets.shape or lengths.shape!=(m,)
            or not all(x.is_contiguous() and x.device==scores.device and x.dtype==torch.int32
                       for x in (lengths,offsets,out))
            or torch.cuda.is_current_stream_capturing()):
        return False
    status=torch.zeros(m+2,dtype=torch.int32,device=scores.device)
    rc=library("dense","r7_dense",5,3)(
        *[x.data_ptr() for x in (scores,lengths,offsets,out,status)],
        m,n,512,torch.cuda.current_stream(scores.device).cuda_stream)
    if rc:
        raise RuntimeError(("R7 resident",rc))
    reason,count=status[:2].tolist()
    if reason:
        if reason!=8 or not 0<count<=256:
            hits.append(f"dense_fallback_resident_{reason}")
            return False
        rows=status[2:2+count]
        subset=torch.empty((count,512),device=scores.device,dtype=torch.int32)
        native(scores.index_select(0,rows),lengths.index_select(0,rows),
               out_offsets=offsets.index_select(0,rows),out_indices=subset)
        out.index_copy_(0,rows.long(),subset)
        hits.append(f"resident_native_{count}")
    if cp8_fusion.audit:
        ref=torch.empty_like(out)
        native(scores,lengths,out_offsets=offsets,out_indices=ref)
        if not torch.equal(out.sort(1).values,ref.sort(1).values):
            raise ValueError(("R7 resident TopK multiset",m,n))
    hits.append("resident")
    return True


def publish_hip(chosen,slots,pages,raw):
    if (not chosen.is_contiguous() or chosen.dtype!=torch.int32 or chosen.shape[1:]!=(512,)
            or slots.device!=chosen.device or slots.ndim!=1 or not slots.is_contiguous()
            or slots.dtype not in (torch.int32,torch.int64)
            or any(x.dtype!=torch.int32 or x.device!=chosen.device or x.shape!=chosen.shape
                   or x.stride(1)!=1 or x.stride(0)<512 for x in (pages,raw) if x is not None)):
        return False
    rc=library("publish","r7_publish",4,4)(
        chosen.data_ptr(),slots.data_ptr(),pages.data_ptr(),raw.data_ptr() if raw is not None else None,
        len(chosen),slots.element_size(),pages.stride(0),raw.stride(0) if raw is not None else 0,
        torch.cuda.current_stream(chosen.device).cuda_stream)
    if rc:
        raise RuntimeError(("R7 publish",rc))
    hits.append("publish_hip")
    return True


def publish(q,kv,weights,ks,ke,lengths,width,slots,pages,raw,native,post):
    import cp8_fusion
    import cp8_compact
    m,n=len(q),len(kv[0])
    tail=options.get("CP8_R7_TAILS")=="1" and m in (1920,1908) and n==width==130000
    if (not (tail or ((m,n,width) in cp8_r5.plans and n in (131072,262144)))
            or q.shape[1:]!=(32,128) or kv[0].shape!=(n,64) or kv[1].shape!=(n,)
            or q.dtype!=torch.bfloat16 or kv[0].dtype not in (torch.int8,torch.uint8)
            or kv[1].dtype!=torch.int32 or weights.dtype!=torch.float32
            or weights.shape!=(m,32) or pages.shape!=(m,512) or slots.ndim!=1
            or slots.numel()<n or any(x.dtype!=torch.int32 or x.shape!=(m,) for x in (ks,ke,lengths))
            or not all(x.is_contiguous() and x.device==q.device for x in (q,*kv,weights,ks,ke,lengths))
            or torch.cuda.is_current_stream_capturing()):
        return False
    splits,mode=(8,0) if tail else cp8_r5.plans[(m,n,width)]
    repair=None
    if options.get("CP8_R7_REPAIR")=="1":
        from r14_attention_m19_live import launcher
        repair=launcher(1024,8192 if n==262144 else 4096)
    first,capacity,buffers=16384,n//8,None
    band=band_mode
    if band in ('pool','narrow','both'):
        import cp8_r7_band
        first,capacity=cp8_r7_band.layout(n,band!='pool')
        if band!='narrow':
            buffers=cp8_r7_band.buffers(q,first,capacity)
        hits.append('band_'+band)
    result=cp8_compact.select(q,*kv,weights,ks,ke,prefix_score,
          library("tails" if tail else "rotcompact","r7_compact",12,6),splits,mode,first,capacity,
          diagnostic=cp8_fusion.audit,
          selector=library("select","r7_track" if repair else "r7_select",5,2),
          lengths=lengths,repair=repair,hits=hits,buffers=buffers)
    chosen,reason=result[:2]
    if reason:
        hits.append(f"dense_fallback_{reason}")
        return False
    fused=options.get("CP8_R7_PUBLISH")=="1" and publish_hip(chosen,slots,pages,raw)
    if not fused or cp8_fusion.audit:
        positions=chosen.sort(1).values
        remapped=slots[positions.long()]
    if cp8_fusion.audit:
        from r14_attention_m13_live import select as baseline_select
        counts,values,ids,limit=result[2:]
        dense=torch.empty((m,n),device=q.device,dtype=torch.float32)
        rc=prefix_score(*[x.data_ptr() for x in (q,*kv,weights,ks,ke,dense)],m,n,n,
                        splits,mode,torch.cuda.current_stream(q.device).cuda_stream)
        if rc:
            raise RuntimeError(("R7 dense reference",rc))
        # Check in strips to bound peak scratch during the audit.
        for lo in range(0,m,64):
            band=slice(lo,lo+64)
            valid=torch.arange(capacity,device=q.device)[None,:]<counts[band,None]
            ref=dense[band].gather(1,ids[band].masked_fill(~valid,0).long())
            if (not torch.equal(ref[valid].view(torch.int32),values[band][valid].view(torch.int32))
                    or not torch.equal((dense[band]>=limit[band,None]).sum(1),counts[band].long())):
                raise ValueError("R7 score filter mismatch")
        selection=torch.empty_like(positions)
        baseline_select(native,dense,lengths,ks,selection,False)
        expected=torch.empty_like(pages)
        logical=torch.empty_like(raw) if raw is not None else None
        post(dense,selection,ks,slots,expected,logical,False)
        if not torch.equal(selection.sort(1).values,positions):
            raise ValueError("R7 TopK multiset mismatch")
        if not torch.equal(expected,remapped) or (raw is not None and not torch.equal(logical,positions)):
            raise ValueError("R7 compact page publication mismatch")
        if fused and (not torch.equal(pages,expected) or (raw is not None and not torch.equal(logical,raw))):
            raise ValueError("R7 HIP publication mismatch")
    if not fused:
        pages.copy_(remapped)
        if raw is not None:
            raw.copy_(positions)
    hits.append("compact")
    return True

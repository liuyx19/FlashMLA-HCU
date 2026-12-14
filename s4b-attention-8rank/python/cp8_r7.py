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


def begin(label):
    global enabled, hits
    enabled = label == "r7"
    hits = []


@lru_cache(None)
def library(name, symbol, ptrs, ints):
    path = build / f"libr7_{name}.so"
    hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    fn = getattr(ct.CDLL(str(path)), symbol)
    fn.argtypes = [ct.c_void_p]*ptrs + [ct.c_int]*ints + [ct.c_void_p]
    fn.restype = ct.c_int
    return fn


def install(scores):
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

"""Diagnostics only. Do not mix with comparative timing."""
import torch


def bands():
    import cp8_compact
    import cp8_r3
    import cp8_r7
    old = cp8_compact.select

    def measured(*args, **kwargs):
        times = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
        stream = torch.cuda.current_stream().cuda_stream
        times[0].record()
        result = old(*args, marks=times[1:4], **kwargs)
        if kwargs.get("defer") is not None:
            # The paired path returns after enqueuing selection. Trace either
            # a single-stream selector or explicitly join its completion event.
            if result[2] is not None:
                torch.cuda.current_stream().wait_event(result[2])
            times[3].record()
        times[4].record()
        labels=("prefix","filter","select") if kwargs.get("defer") is not None else (
                "prefix","filter","select","status_repair")
        for name, a, b in zip(labels,times,times[1:]):
            cp8_r3.events.append((name,a,b,stream))
        return result

    cp8_compact.select = measured
    cp8_r3.wrap(cp8_r7,"publish_hip","publish")
    cp8_r3.wrap(cp8_r7,"publish","band")
    cp8_r3.wrap(torch.distributed,"all_gather_into_tensor","gather")
    cp8_r3.wrap(torch.distributed,"all_reduce","reduce")


def device_profile(run, state, out, case, rank):
    import os
    aligned=os.getenv("CP8_R8_ALIGN")=="1"
    if rank and not aligned:
        return run(state)
    from torch.profiler import profile, ProfilerActivity
    if aligned:
        out=out/f"rank{rank}"
        out.mkdir(exist_ok=True)
    path = out / (case.replace("/", "-") + ".trace.json")
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        if aligned:
            torch.distributed.barrier()
            torch.cuda.synchronize()
            with torch.autograd.profiler.record_function("r8_measured"):
                result=run(state)
                torch.cuda.synchronize()
        else:
            result = run(state)
            torch.cuda.synchronize()
    trace.export_chrome_trace(str(path))
    return result


def norm_check(cls):
    import cp8_r8
    import cp8_fusion
    from lightop.quant import per_token_quant_int8
    from sglang.srt.layers.fused_rms_quant import Int8PerTokenInput
    old = cls._normalize_q_lora
    if getattr(old, "_r8_norm",False):
        return

    def check(self, x):
        y, pair = old(self, x)
        if cp8_r8.active and cp8_fusion.audit:
            if isinstance(pair, Int8PerTokenInput):
                a,sa = per_token_quant_int8(y)
                ni = int((a!=pair.q).sum())
                ns = int((sa.view(torch.int32).reshape(-1)!=pair.scale.view(torch.int32).reshape(-1)).sum())
                cp8_r8.hits.append(f"norm_{ni}_{ns}")
            else:
                cp8_r8.hits.append("norm_"+type(pair).__name__)
        return y,pair
    check._r8_norm=True
    cls._normalize_q_lora = check


def check_range(q,k,sf,w):
    import cp8_r8
    def count(t):
        t=t.reshape(-1,128)
        peak=t.abs().amax(-1)
        e=((peak.contiguous().view(torch.int32)>>23)&255)-127
        scale=torch.exp2((e-6).float())
        y=t/scale[:,None]
        bad=((t!=y.round()*scale[:,None]) | (y.abs()>127)).any(-1)
        bad=bad & (peak!=0)
        groups=torch.nn.functional.pad(bad,(0,-len(bad)%32))
        return int(bad.sum()),int(e[peak>0].min()),int(e.max()),int(groups.view(-1,32).any(-1).sum())
    codes=k.view(torch.uint8)
    mag=torch.tensor([0,.5,1,1.5,2,3,4,6],device=q.device)
    code=torch.stack((codes&7,(codes>>4)&7),-1).view(len(k),4,32)
    exps=sf.view(torch.uint8).view(-1,4).int()-127
    decoded=mag[code.long()]*torch.exp2(exps.float())[:,:,None]
    qc=count(q.float())
    kc=count(decoded)
    cp8_r8.hits.append("span_"+"_".join(map(str,(len(k),*qc,*kc))))
    print("R8SPAN",torch.distributed.get_rank(),len(k),qc,kc,float(w.abs().max()),flush=True)

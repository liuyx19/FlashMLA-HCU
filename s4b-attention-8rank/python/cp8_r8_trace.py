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
        times[4].record()
        for name, a, b in zip(("prefix","filter","select","status_repair"),times,times[1:]):
            cp8_r3.events.append((name,a,b,stream))
        return result

    cp8_compact.select = measured
    cp8_r3.wrap(cp8_r7,"publish_hip","publish")
    cp8_r3.wrap(cp8_r7,"publish","band")
    cp8_r3.wrap(torch.distributed,"all_gather_into_tensor","gather")
    cp8_r3.wrap(torch.distributed,"all_reduce","reduce")


def device_profile(run, state, out, case, rank):
    if rank:
        return run(state)
    from torch.profiler import profile, ProfilerActivity
    path = out / (case.replace("/", "-") + ".trace.json")
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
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

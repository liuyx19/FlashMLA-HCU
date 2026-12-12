"""Opt-in CP8 stage measurements. They include host launch gaps on the selected stream."""
import functools
import sys
import torch

events = []


def wrap(owner, attr, name):
    func = getattr(owner, attr, None)
    if not callable(func) or hasattr(func, "_marked"):
        return

    @functools.wraps(func)
    def timed(*args, **kwargs):
        stream = torch.cuda.current_stream()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        label = name
        if name == "linear":
            label += str(tuple(args[0].shape))
        events.append((label, a, b, stream.cuda_stream))
        a.record(stream)
        out = func(*args, **kwargs)
        b.record(stream)
        return out
    timed._marked = True
    setattr(owner, attr, timed)


def profile(layer, backend, flash, scores):
    import cp8_query
    import cp8_r2
    import sglang.srt.models.deepseek_v4 as model
    from sglang.srt.layers.quantization.compressed_tensors import quant_ops
    wrap(type(layer), "_project_wo_b", "WoB")
    wrap(type(layer), "_compute_q_b", "Q")
    wrap(type(backend), "_forward_attention", "attention")
    wrap(quant_ops, "triton_scaled_mm", "linear")
    wrap(cp8_query, "fused", "Q.kernel")
    wrap(cp8_r2, "output", "WoA")
    wrap(flash, "invoke", "FlashMLA")
    wrap(scores, "compute_score", "score")
    from sglang.kernels.ops.attention import dsv4
    for name,mod in list(sys.modules.items()):
        if (name.startswith("sglang.") and "attention" in name
                and "topk_transform_ragged_v2" in vars(mod)):
            wrap(mod,"topk_transform_ragged_v2","topk")
    wrap(dsv4,"topk_transform_ragged_v2","topk")
    for key in ("maybe_prefetch_cp_kv_swa","maybe_prefetch_cp_kv_extra","maybe_wait_cp_kv_swa_prefetch"):
        wrap(model, key, key)
    for key, mod in list(sys.modules.items()):
        if key.endswith(".broadcast") and "sglang" in key:
            for op in ("start","finish","launch"):
                wrap(mod,op,"broadcast."+op)
    events.clear()

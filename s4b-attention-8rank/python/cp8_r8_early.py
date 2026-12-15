"""Overlap expanded Q with input gathering, never reorder collectives."""
from functools import lru_cache
import torch
import cp8_r8 as r8
import cp8_fusion
from sglang.srt.layers.fused_rms_quant import Int8PerTokenInput


@lru_cache(None)
def producer(device):
    return torch.cuda.Stream(device=device)


def start_query(layer, x, pos, batch):
    if (not r8.active or not 1026<=len(pos)<=4096 or
            torch.cuda.is_current_stream_capturing()):
        return None
    from b123_live_hooks import query_prepare
    src = x.x if isinstance(x,Int8PerTokenInput) else x
    if not isinstance(src,torch.Tensor) or src.shape!=(len(pos),1280):
        return None
    current = torch.cuda.current_stream(src.device)
    side = producer(src.device)
    side.wait_stream(current)
    with torch.cuda.stream(side):
        result = query_prepare(layer,x,pos,None,batch)
        done = side.record_event()
    r8.hits.append("early_q")

    def consume():
        current.wait_event(done)
        result.record_stream(current)
        if cp8_fusion.audit:
            ref = query_prepare(layer,x,pos,None,batch)
            if not torch.equal(result.view(torch.int16),ref.view(torch.int16)):
                raise ValueError("early Q differs from serial Q")
        return result
    return consume

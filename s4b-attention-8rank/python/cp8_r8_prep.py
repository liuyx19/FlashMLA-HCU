"""Queue Indexer operands ahead of CP compression within one request only."""
from contextvars import ContextVar
from functools import lru_cache
import torch
import cp8_r8 as r8
import cp8_fusion

pending=ContextVar("r8_pending",default=None)


@lru_cache(None)
def secondary(device):
    return torch.cuda.Stream(device=device)


def same(a,b):
    return (a.shape==b.shape and a.stride()==b.stride() and a.dtype==b.dtype and
            a.device==b.device and a.data_ptr()==b.data_ptr())


def consume(data,idx,slot,current_arg):
    if (data is None or idx is not data["idx"] or slot not in data
            or not same(current_arg,data[slot+"_in"])):
        return None
    val=data.pop(slot)
    stream=torch.cuda.current_stream(val.device)
    if not data["waited"]:
        stream.wait_event(data["done"])
        data["waited"]=stream
    elif data["waited"]!=stream:
        stream.wait_event(data["done"])
    val.record_stream(stream)
    r8.hits.append("ahead_"+slot)
    return val


def install(layer):
    idx=getattr(layer,"indexer",None)
    if idx is None or getattr(idx,"wq_b",None) is None:
        return
    import r14_attention_m67_live as m67
    from sglang.srt.layers.attention import deepseek_v4_backend as mod
    cls=mod.DeepseekV4AttnBackend
    if getattr(cls,"_r8_ahead",False):
        return
    old=cls._forward_low_ratio_sources_cp
    query=m67.query
    head=type(idx).head_weights

    def prepare(self,*,layer,x,q_lora,positions,forward_batch,run_compressor,run_indexer):
        def run():
            return old(self,layer=layer,x=x,q_lora=q_lora,positions=positions,
                       forward_batch=forward_batch,run_compressor=run_compressor,run_indexer=run_indexer)
        indexer=layer.indexer
        if (not r8.active or not run_indexer or indexer is None or not run_compressor
                or not 512<=len(x)<=4096 or not self._use_dense_fp4_prefill_indexer(forward_batch)
                or positions.dtype!=torch.int64 or not positions.is_contiguous()
                or not q_lora.is_contiguous() or q_lora.shape!=(len(x),1280)
                or torch.cuda.is_current_stream_capturing()):
            return run()
        lens=forward_batch.extend_seq_lens_cpu
        if lens is None or len(lens)!=1 or int(lens[0])!=len(x)*mod.get_parallel().attn_cp_size:
            return run()
        stream=torch.cuda.current_stream(x.device)
        aux=secondary(x.device)
        aux.wait_stream(stream)
        with torch.cuda.stream(aux):
            projected=query(indexer,layer,q_lora,positions,forward_batch)
            weights=head(indexer,x)
            done=aux.record_event()
        state={"idx":indexer,"q_in":q_lora,"w_in":x,"pos":positions,"layer":layer,
               "q":projected,"w":weights,"waited":None,"done":done}
        token=pending.set(state)
        try:
            return run()
        finally:
            pending.reset(token)
            if not state["waited"]:
                stream.wait_event(done)
            if "q" in state or "w" in state:
                r8.hits.append("ahead_miss")

    def take_query(indexer,layer,q_lora,pos,batch):
        d=pending.get()
        if d is None or d["layer"] is not layer or not same(d["pos"],pos):
            return query(indexer,layer,q_lora,pos,batch)
        val=consume(d,indexer,"q",q_lora)
        if val is None:
            return query(indexer,layer,q_lora,pos,batch)
        if cp8_fusion.audit:
            ref=query(indexer,layer,q_lora,pos,batch)
            if not torch.equal(ref.view(torch.int16),val.view(torch.int16)):
                raise ValueError("Indexer query across streams")
        return val

    def take_head(self,*args,**kwargs):
        if len(args)!=1 or kwargs:
            return head(self,*args,**kwargs)
        val=consume(pending.get(),self,"w",args[0])
        if val is None:
            return head(self,*args)
        if cp8_fusion.audit:
            ref=head(self,*args)
            if not torch.equal(ref.view(torch.int16),val.view(torch.int16)):
                raise ValueError("Indexer weights across streams")
        return val

    cls._r8_ahead=True
    cls._forward_low_ratio_sources_cp=prepare
    m67.query=take_query
    type(idx).head_weights=take_head

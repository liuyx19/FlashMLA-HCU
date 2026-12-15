"""Issue the independent SWA broadcast after CP compression, before local scoring."""
from contextvars import ContextVar
import torch
import cp8_r8 as r8

call=ContextVar("r8_prefetch_call",default=None)


def install(layer,backend):
    import sglang.srt.models.deepseek_v4 as model
    cls,impl=type(layer),type(backend)
    prev=cls._forward_prepare
    if getattr(prev,"_prefetch_r8",False):
        return
    index=impl._low_ratio_index_topk_extend
    swa=model.maybe_prefetch_cp_kv_swa

    def prepare(self,x,positions,forward_batch,*args,**kwargs):
        if (not r8.active or not kwargs.get("overlap_layer_split_prefetch")
                or self.indexer is None or self.compressor is None
                or not forward_batch.forward_mode.is_context_parallel_extend()
                or min(forward_batch.extend_seq_lens_cpu,default=0)<8192
                or torch.cuda.is_current_stream_capturing()):
            return prev(self,x,positions,forward_batch,*args,**kwargs)
        state=[self,forward_batch,None]
        token=call.set(state)
        try:
            out=prev(self,x,positions,forward_batch,*args,**kwargs)
            if state[2] is not None:
                raise RuntimeError("unpaired R8 prefetch")
            return out
        finally:
            call.reset(token)

    def earlier(self,layer,x,q_lora,pos,forward_batch,*args,**kwargs):
        state=call.get()
        if (state is not None and layer is state[0] and forward_batch is state[1]
                and state[2] is None and self.forward_metadata.sparse_prefill_cache is not None):
            pool=model.get_token_to_kv_pool()
            swa(pool,layer.layer_id,forward_batch)
            state[2]=pool
            r8.hits.append("swa_early")
        return index(self,layer,x,q_lora,pos,forward_batch,*args,**kwargs)

    def once(pool,layer_id,forward_batch=None):
        state=call.get()
        if (state is not None and state[2] is pool and state[0].layer_id==layer_id
                and state[1] is forward_batch):
            state[2]=None
            return
        return swa(pool,layer_id,forward_batch)

    prepare._prefetch_r8=True
    cls._forward_prepare=prepare
    impl._low_ratio_index_topk_extend=earlier
    model.maybe_prefetch_cp_kv_swa=once

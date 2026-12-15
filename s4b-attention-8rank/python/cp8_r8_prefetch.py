"""Issue the independent SWA broadcast after CP compression, before local scoring."""
from contextvars import ContextVar
from functools import lru_cache
import torch
import cp8_r8 as r8

call=ContextVar("r8_prefetch_call",default=None)
pending=ContextVar("r8_delayed",default=None)

@lru_cache(None)
def setup_stream(device):
    return torch.cuda.Stream(device=device)

def drain(later=False):
    task=pending.get()
    if task:
        if task[0][0] is None:
            if not later:
                join()
            return
        aux,main=task[0][2:]
        with torch.cuda.stream(aux):
            for fn,args,_,_ in task:
                fn(*args)
                if len(args)==4:
                    # A6 creates the compact mapping on aux. The attention
                    # consumer on main can outlive the Python cache object.
                    item=getattr(args[1],"_a6_pending",None)
                    if item is not None:
                        for t in (item.read_indices,item.selected,item.physical_pages):
                            t.record_stream(main)
        task.clear()
        if later:
            task.append((None,None,aux,main))
        else:
            main.wait_stream(aux)
        r8.hits.append("delayed_kv")

def join():
    task=pending.get()
    if task and task[0][0] is None:
        _,_,aux,main=task.pop()
        main.wait_stream(aux)
        r8.hits.append("late_join")
    else:
        drain()


def install(layer,backend):
    import sglang.srt.models.deepseek_v4 as model
    cls,impl=type(layer),type(backend)
    prev=cls._forward_prepare
    if cls.__dict__.get("_prefetch_r8",False):
        return
    index=impl._low_ratio_index_topk_extend
    swa=model.maybe_prefetch_cp_kv_swa
    mode=r8.options.get("CP8_R8_DELAY")
    if mode in ("both","extra"):
        import a6_live_gate as a6
        launch=a6.launch
        def defer(backend,pool,layer,batch):
            task=pending.get()
            if task is None or len(task)>=(2 if mode=="both" else 1):
                return launch(backend,pool,layer,batch)
            main=torch.cuda.current_stream()
            aux=setup_stream(main.device)
            aux.wait_stream(main)
            task.append((launch,(backend,pool,layer,batch),aux,main))
        a6.launch=defer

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
            delay=(mode in ("both","extra") and layer.compress_ratio==2
                    and len(forward_batch.seq_lens_cpu)==1
                    and int(forward_batch.seq_lens_cpu[0])>=65536)
            if not delay or mode!="both":
                swa(pool,layer.layer_id,forward_batch)
            state[2]=pool
            r8.hits.append("swa_early")
            if delay:
                tasks=[]
                if mode=="both":
                    main=torch.cuda.current_stream()
                    aux=setup_stream(main.device)
                    aux.wait_stream(main)
                    tasks.append((swa,(pool,layer.layer_id,forward_batch),aux,main))
                    r8.hits.append("swa_delay")
                token=pending.set(tasks)
                try:
                    result=index(self,layer,x,q_lora,pos,forward_batch,*args,**kwargs)
                    if pending.get():
                        join()
                        r8.hits.append("delayed_miss")
                    return result
                finally:
                    pending.reset(token)
        return index(self,layer,x,q_lora,pos,forward_batch,*args,**kwargs)

    def once(pool,layer_id,forward_batch=None):
        state=call.get()
        if (state is not None and state[2] is pool and state[0].layer_id==layer_id
                and state[1] is forward_batch):
            state[2]=None
            return
        return swa(pool,layer_id,forward_batch)

    cls._prefetch_r8=True
    if r8.options.get("CP8_R8_POSTPONE")=="1":
        import cp8_r8_publication
        cp8_r8_publication.install(cls,impl)
    cls._forward_prepare=prepare
    impl._low_ratio_index_topk_extend=earlier
    model.maybe_prefetch_cp_kv_swa=once

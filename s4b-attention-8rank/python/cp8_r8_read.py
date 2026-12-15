"""Load both natural and sampled index-K with one pass over the paged input."""
import torch
import cp8_fusion
import cp8_r8 as r8


def install(backend):
    cls=type(backend)
    old=cls._low_ratio_index_topk_dense
    if getattr(old,"_r8_gather",False):
        return
    import lightop
    get=lightop.dsv41_gather_index_k_fp4
    from contextvars import ContextVar
    enabled=ContextVar("sample_gather",default=False)

    def dense(self,layer,x,q_lora,pos,forward_batch,q_lens,q_lens_cpu):
        active=(r8.active and layer.compress_ratio==2 and len(q_lens_cpu)==1 and
                2048<=q_lens_cpu[0]<=4096 and r8.options.get("CP8_R8_SPREAD")=="1")
        token=enabled.set(active)
        try:
            return old(self,layer,x,q_lora,pos,forward_batch,q_lens,q_lens_cpu)
        finally:
            enabled.reset(token)

    def gather(cache,slots,page_size):
        n=slots.numel()
        if (not enabled.get() or not 61440<=n<=262144 or page_size not in (64,128)
                or slots.shape!=(n,) or slots.dtype!=torch.int64 or not slots.is_contiguous()
                or cache.ndim!=2 or cache.dtype!=torch.uint8 or not cache.is_cuda
                or cache.device!=slots.device or not cache.is_contiguous()
                or cache.shape[1]!=68*page_size or cache.data_ptr()%16
                or torch.cuda.is_current_stream_capturing()):
            return get(cache,slots,page_size)
        k=torch.empty((n,64),device=cache.device,dtype=torch.int8)
        sf=torch.empty((n,),device=cache.device,dtype=torch.int32)
        ks,ss=torch.empty_like(k),torch.empty_like(sf)
        err=torch.zeros(1,device=cache.device,dtype=torch.int32)
        step=(n-16384)//4096
        fn=r8.library("checked_gather","r8_gather",7,5)
        rc=fn(*[t.data_ptr() for t in (cache,slots,ks,ss,k,sf,err)],
              n,step,page_size,len(cache),8,torch.cuda.current_stream(cache.device).cuda_stream)
        if rc:
            raise RuntimeError(("R8 fused gather",rc))
        if cp8_fusion.audit:
            if err.item():
                raise ValueError("Invalid FP4 slot")
            a,b=get(cache,slots,page_size)
            if not torch.equal(a,k) or not torch.equal(b,sf):
                raise ValueError("FP4 key or scale layout")
        k._r8_sample=(ks,ss,err,sf.data_ptr())
        r8.hits.append("read_both")
        return k,sf

    dense._r8_gather=True
    cls._low_ratio_index_topk_dense=dense
    lightop.dsv41_gather_index_k_fp4=gather

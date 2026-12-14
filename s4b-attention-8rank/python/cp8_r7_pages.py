"""Exact local page counts and ordered compaction for CP8 transfer lists."""
import torch
import cp8_fusion
import cp8_r7


def mark(idx,page,n):
    mask=torch.empty(n,device=idx.device,dtype=torch.int32)
    fn=cp8_r7.library("pages","r7_mark",2,4)
    rc=fn(idx.data_ptr(),mask.data_ptr(),idx.element_size(),idx.numel(),page,n,
          torch.cuda.current_stream(idx.device).cuda_stream)
    if rc:
        raise RuntimeError(("R7 mark pages",rc))
    return mask


def compact(mask,cap):
    out=torch.empty(cap,dtype=torch.int64,device=mask.device)
    fn=cp8_r7.library("pages","r7_pages",2,2)
    rc=fn(mask.data_ptr(),out.data_ptr(),mask.numel(),cap,
          torch.cuda.current_stream(mask.device).cuda_stream)
    if rc:
        raise RuntimeError(("R7 compact pages",rc))
    return out


def install():
    from sglang.srt.mem_cache.cp_cache_layer_split import staging, deepseek_v4_pool
    original=deepseek_v4_pool.active_pages_for_indices

    def active(indices,page_size,max_pages,pynccl_comm,static_size=None):
        if cp8_r7.enabled and cp8_fusion.audit and cp8_r7.options.get("CP8_R7_GEOMETRY"):
            print("R7_PAGES",tuple(indices.shape),indices.stride(),indices.dtype,
                  page_size,max_pages,static_size,flush=True)
        if (not cp8_r7.enabled or not indices.is_cuda or not indices.is_contiguous()
                or indices.dtype not in (torch.int32,torch.int64) or indices.numel()>=2**30
                or page_size<=0 or page_size&(page_size-1) or not 0<max_pages<=32768
                or (static_size is not None and not 0<static_size<=32768)
                or torch.cuda.is_current_stream_capturing()):
            return original(indices,page_size,max_pages,pynccl_comm,static_size)
        mask=mark(indices,page_size,max_pages)
        if cp8_fusion.audit:
            ref=staging.build_active_pages_mask(indices,page_size,max_pages)
            if not torch.equal(mask,ref):
                raise ValueError("R7 page counts")
        mask=staging.all_reduce_active_pages_mask(mask,pynccl_comm)
        if static_size is None:
            cp8_r7.hits.append("mark_pages")
            return torch.nonzero(mask,as_tuple=False).flatten()
        out=compact(mask,static_size)
        if cp8_fusion.audit:
            ref=torch.nonzero_static(mask,size=static_size,fill_value=-1).flatten()
            if not torch.equal(out,ref):
                raise ValueError("R7 static active pages")
        cp8_r7.hits.append("static_pages")
        return out
    deepseek_v4_pool.active_pages_for_indices=active

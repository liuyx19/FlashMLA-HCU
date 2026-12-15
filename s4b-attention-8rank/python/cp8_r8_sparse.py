"""Direct launch for a single live candidate request, with fresh page metadata."""
import torch
from lightop.attention import mqa
from lightop.fuse_topk_transform import topk_transform_ragged_v2
import cp8_fusion
import cp8_r7
import cp8_r8 as r8


def install():
    old=mqa.prefill_sparse_mqa_fused
    if getattr(old,"_r8",False):
        return

    def request(q,w,table,pos,**kw):
        if not r8.active or not 1<=len(q)<=16 or len(kw["rows_per_request"])!=1:
            return old(q,w,table,pos,**kw)
        n=len(q)
        width=kw["num_max_sparse_blocks"]
        limit=kw["index_topk"]
        loc=kw["request_pool_indices"]
        pages=kw["out_page_indices"]
        raw=kw.get("out_raw_indices")
        ctx=kw["context_lens_per_request"][0]
        blocks=kw["request_block_ids"][0]
        mapping=kw["req_to_token"]
        sz=kw["page_size"]
        ratio=kw["compress_ratio"]
        cache=kw["k_cache"]
        if (kw["rows_per_request"][0]!=n or ctx<=0 or blocks is None or limit!=512
                or sz<=0 or sz%8 or ratio<=0 or cache.ndim!=4
                or not cache.shape[0] or cache.shape[1:]!=(sz,1,68)
                or not cache.is_contiguous() or cache.element_size()!=1
                or mapping.ndim!=2 or mapping.stride(1)!=1 or blocks.ndim!=2
                or loc.dtype not in (torch.int32,torch.int64)
                or mapping.dtype not in (torch.int32,torch.int64)
                or any(t.device!=q.device for t in (w,table,pos,cache,loc,mapping,pages,blocks))
                or not kw.get("combine_preparation",True) or q.shape!=(n,32,128)
                or q.dtype!=torch.bfloat16 or w.dtype!=q.dtype or w.shape!=(n,32)
                or loc.numel()!=1 or not loc.is_contiguous() or pos.numel()!=n
                or not 0<width<=4096 or width%4 or blocks.shape[0]!=n or blocks.stride(1)!=1
                or blocks.dtype!=torch.int32 or pages.shape!=(n,limit)
                or pages.dtype!=torch.int32 or pages.stride(1)!=1
                or (raw is not None and (raw.shape!=(n,limit) or raw.device!=q.device
                                         or raw.dtype!=torch.int32 or raw.stride(1)!=1))
                or kw.get("budget_bytes",1<<30)<n*(width*64+8*((ctx+sz-1)//sz)+24576)
                or torch.cuda.is_current_stream_capturing()):
            return old(q,w,table,pos,**kw)
        flags=cp8_r7.empty("sparse_flags",(n,),q.device,torch.int32)
        native=mqa._native_prefill_fusion_backend()
        p,sf,ws,lens,valid,pairs,zeros,ids,pt=native.prefill_sparse_native_prepare_query(
            q,w,table,pos,kw["rope_dim"],kw["weight_scale"],ratio,width,True,
            blocks,mapping,loc,ctx,sz,flags,8)
        logits=mqa._prefill_current_sparse_backend().prefill_sparse_fp8_fp4_paged_mqa_logits(
            p,sf,cache,ws,lens,pt.unsqueeze(0).expand(n,-1),pairs,ids,width,
            8,torch.cuda.get_device_properties(q.device).multi_processor_count,True,0)
        picked=cp8_r7.empty("sparse_top",(n,limit),q.device,torch.int32)
        topk_transform_ragged_v2(logits,valid,out_offsets=zeros,out_indices=picked)
        logical=raw if raw is not None else cp8_r7.empty("sparse_ids",picked.shape,q.device,torch.int32)
        native.prefill_sparse_native_finalize(
            picked,ids,lens,valid,logical,pages,mapping,loc,ratio,flags)
        if cp8_fusion.audit:
            ref,logical_ref=torch.empty_like(pages),torch.empty_like(logical)
            old(q,w,table,pos,**dict(kw,out_page_indices=ref,out_raw_indices=logical_ref))
            if not torch.equal(pages,ref) or not torch.equal(logical,logical_ref):
                raise ValueError("single-request sparse selection")
        r8.hits.append("sparse_"+str(width))
    request._r8=True
    mqa.prefill_sparse_mqa_fused=request

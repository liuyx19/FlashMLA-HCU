"""Single-request C2 position expansion with replay-time verification."""
import torch
import triton
import triton.language as tl
import cp8_r8 as r8
import cp8_fusion


@triton.jit
def expand_pages(table, real, first, offsets, out, total, rows, ts, cs, page:tl.constexpr,
                 selected=None,physical=None):
    block=tl.program_id(0)
    idx=block*256+tl.arange(0,256)
    valid=tl.load(real)>0
    row=tl.minimum(tl.load(first),rows-1).to(tl.int64)
    pid=tl.load(table+row*ts+(idx//page)*cs,(idx<total)&valid,-1).to(tl.int64)
    tl.store(out+idx,tl.maximum(pid*page+idx%page,0).to(tl.int32),idx<total)
    if selected is not None:
        slot=tl.maximum(pid,0)
        keep=(idx<total)&(idx%page==0)
        tl.store(selected+idx//page,slot.to(tl.int32),keep)
        tl.store(physical+idx//page,slot,keep)
    if block==0:
        tl.store(out+total,0)
        tl.store(out+total+1,total+tl.load(offsets))


def install():
    from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import SparsePrefillChunkCache,CompressedGather
    old=SparsePrefillChunkCache.ensure_compressed
    if getattr(old,"_r8",False):
        return

    def ensure(self,compress_ratio,page_table,c_page_size):
        if not r8.active or compress_ratio!=2 or self.num_reqs!=1:
            return old(self,compress_ratio,page_table,c_page_size)
        cached=self.compressed.get(compress_ratio)
        if cached is not None:
            return cached
        total=max(self.max_seq_len//compress_ratio,1)
        real=self.real_query_seq_lens
        if (not self.num_qo_tokens or not self.compact_seq_lens_cpu or real is None
                or self.compact_seq_lens_cpu[0]!=self.max_seq_len or c_page_size not in (64,128)
                or total+self.swa_token_ids.numel()>=2**31 or page_table.ndim!=2
                or page_table.shape[0]<self.num_qo_tokens or total>page_table.shape[1]*c_page_size
                or page_table.dtype not in (torch.int32,torch.int64)
                or not page_table.is_cuda or torch.cuda.is_current_stream_capturing()):
            return old(self,compress_ratio,page_table,c_page_size)
        buffer=torch.empty(total+2,dtype=torch.int32,device=page_table.device)
        pages=triton.cdiv(total,c_page_size)
        p32=p64=None
        if r8.options.get("CP8_R8_MAP")=="1":
            p32=buffer.new_empty(pages)
            p64=torch.empty(pages,device=page_table.device,dtype=torch.int64)
        expand_pages[(triton.cdiv(total,256),)](page_table,real,self.query_start_loc,self.swa_offsets,
                          buffer,total,self.num_qo_tokens,*page_table.stride(),c_page_size,p32,p64,num_warps=4)
        result=CompressedGather(buffer[:total],buffer[total:total+1],buffer[-1:])
        if p32 is not None:
            if cp8_fusion.audit:
                want=result.flat_token_ids[::c_page_size]//c_page_size
                assert torch.equal(want,p32) and torch.equal(want.long(),p64)
            result.flat_token_ids._r8_pages=(p32,p64,c_page_size)
        if cp8_fusion.audit:
            expected=old(self,compress_ratio,page_table,c_page_size)
            for key in ("flat_token_ids","compressed_base","swa_base"):
                a,b=getattr(expected,key),getattr(result,key)
                if a.dtype!=b.dtype or not torch.equal(a,b):
                    raise ValueError(("C2 metadata",key))
        self.compressed[compress_ratio]=result
        r8.hits.append("compact_meta")
        return result
    ensure._r8=True
    SparsePrefillChunkCache.ensure_compressed=ensure

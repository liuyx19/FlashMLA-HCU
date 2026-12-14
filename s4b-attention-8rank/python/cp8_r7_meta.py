"""Build all CP8 single-request sparse prefill metadata in one pass."""
from functools import wraps
import torch
import triton
import triton.language as tl
import cp8_fusion
import cp8_r6
import cp8_r7


@triton.jit
def _single(SEQ, EXT, START, POS, REQ, TOK, MAP, OUT,
            N:tl.constexpr, TOTAL:tl.constexpr, RANK:tl.constexpr,
            STRIDE:tl.constexpr, ROWS:tl.constexpr, ALIGN:tl.constexpr):
    pid = tl.program_id(0)
    seq = tl.load(SEQ).to(tl.int32)
    ext = tl.load(EXT).to(tl.int32)
    start = tl.load(START).to(tl.int32)
    real = tl.maximum(0, (ext + 7 - (RANK + 8 - start % 8) % 8) // 8)
    gather = tl.minimum(seq, ext + 127)
    first = seq - gather
    P:tl.constexpr = 8*ALIGN
    T:tl.constexpr = P + tl.cdiv(N,ALIGN)*ALIGN
    L:tl.constexpr = T + tl.cdiv(TOTAL,ALIGN)*ALIGN
    I:tl.constexpr = L + tl.cdiv(N,ALIGN)*ALIGN
    if pid == 0:
        tl.store(OUT, seq)
        tl.store(OUT+ALIGN, 0)
        tl.store(OUT+ALIGN+1, N)
        tl.store(OUT+3*ALIGN, first)
        tl.store(OUT+4*ALIGN, gather)
        tl.store(OUT+5*ALIGN, 0)
        tl.store(OUT+5*ALIGN+1, gather)
        tl.store(OUT+7*ALIGN, real)
    # Coalesced request-table reads and one indirect page lookup per token.
    if pid < tl.cdiv(TOTAL, 128):
        i = pid*128 + tl.arange(0,128)
        req = tl.load(REQ).to(tl.int64)
        tid = tl.load(TOK+req*STRIDE+first+i,i<TOTAL,other=0)
        swa = tl.load(MAP+tid.to(tl.int64),i<TOTAL,other=0)
        tl.store(OUT+T+i,swa,i<TOTAL)
    if pid < tl.cdiv(N, ROWS):
        r = pid*ROWS + tl.arange(0,ROWS)
        pos = tl.load(POS+r,(r<real)&(r<N),other=0).to(tl.int32)-1
        length = tl.minimum(pos+1,128)
        tl.store(OUT+P+r,pos,r<N)
        tl.store(OUT+L+r,length,r<N)
        j = tl.arange(0,128)[None,:]
        idx = (pos+1-length-first)[:,None]+j
        # Initialize unused columns even when the HCU op leaves them unwritten.
        tl.store(OUT+I+r[:,None]*128+j,
                 tl.where(j<length[:,None],idx,0),r[:,None]<N)


def build(mod, backend, batch, core, n):
    if cp8_fusion.audit and cp8_r7.options.get("CP8_R7_GEOMETRY"):
        print("R7_META",n,backend.forward_metadata.late_layer_tail is not None,
              core.request_window_layout is not None,batch.extend_seq_lens_cpu,
              mod.dsa_use_prefill_cp(batch),core.seq_lens_casual.shape,flush=True)
    if (backend.forward_metadata.late_layer_tail is not None or
            core.request_window_layout is not None or n<=0 or
            batch.extend_seq_lens_cpu is None or len(batch.extend_seq_lens_cpu)!=1
            or batch.seq_lens_cpu is None or batch.seq_lens_cpu.shape!=(1,)
            or batch.extend_start_loc is None or not mod.dsa_use_prefill_cp(batch)
            or mod.get_parallel().attn_cp_size!=8 or mod.SWA_WINDOW!=128):
        return None
    from sglang.srt.layers.attention.dsv4 import sparse_prefill_utils
    if sparse_prefill_utils._hcu_combine_topk_swa_indices is None:
        return None
    seq,ext,start=batch.seq_lens,batch.extend_seq_lens,batch.extend_start_loc
    pos,req=core.seq_lens_casual,batch.req_pool_indices
    tok=backend.req_to_token
    pool=backend.token_to_kv_pool
    mapping=pool.full_to_swa_index_mapping
    tensors=(seq,ext,start,pos,req,tok,mapping)
    if (any(x is None or x.dtype not in (torch.int32,torch.int64)
            or not x.is_cuda or x.device!=seq.device for x in tensors)
            or not all(x.shape==(1,) for x in (seq,ext,start,req))
            or pos.ndim!=1 or pos.numel()<n or not pos.is_contiguous()
            or tok.ndim!=2 or tok.stride(1)!=1 or mapping.ndim!=1 or not mapping.is_contiguous()
            or torch.cuda.is_current_stream_capturing()):
        return None
    length=int(batch.seq_lens_cpu[0])
    total=min(length,int(batch.extend_seq_lens_cpu[0])+127)
    if total<=0 or length>tok.shape[1]:
        return None
    rank=mod.get_parallel().attn_cp_rank
    # Preserve allocator alignment even with a 127-token SWA history.
    a=64
    p=8*a
    t=p+triton.cdiv(n,a)*a
    l=t+triton.cdiv(total,a)*a
    ix=l+triton.cdiv(n,a)*a
    out=torch.empty(ix+128*n,device=seq.device,dtype=torch.int32)
    grid=(max(triton.cdiv(n,8),triton.cdiv(total,128)),)
    cp8_r6.fast(_single,grid,(*tensors,out,n,total,rank,tok.stride(0),8,a),8,num_warps=4)
    compact=backend.is_dsv41 and mod._use_dsv41_compact_sparse_prefill_workspace(batch)
    return mod.SparsePrefillChunkCache(
        num_reqs=1,num_qo_tokens=n,max_seq_len=length,swa_window_size=128,
        swa_page_size=pool.get_swa_key_page_size(),seq_lens=out[:1],
        query_start_loc=out[a:a+2],query_pos=out[p:p+n],swa_token_ids=out[t:t+total],
        swa_first_pos=out[3*a:3*a+1],swa_gather_lens=out[4*a:4*a+1],swa_offsets=out[5*a:5*a+2],
        real_query_seq_lens=out[7*a:7*a+1],compact_seq_lens_cpu=(length,) if compact else None,
        c0_combined_indices=out[ix:].view(n,128),c0_combined_lens=out[l:l+n])


def audit_window(cache,indices):
    from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import combine_topk_swa_indices
    ref=cache.c0_combined_indices
    lens=cache.c0_combined_lens
    if indices.shape!=ref.shape or indices.dtype!=ref.dtype or indices.device!=ref.device:
        raise ValueError("R7 window layout mismatch")
    valid=torch.arange(128,device=ref.device)[None,:]<lens[:,None]
    if not torch.equal(indices,ref.masked_fill(~valid,0)):
        raise ValueError("R7 logical window mismatch")
    # Identify exactly which columns the HCU reference actually writes.
    for marker in (0x12345678,-12345678):
        filled=torch.full_like(ref,marker)
        actual,length=combine_topk_swa_indices(
            torch.zeros_like(ref[:,:1]),cache.query_start_loc,cache.query_pos,
            cache.seq_lens,cache.swa_gather_lens,torch.zeros_like(cache.seq_lens),
            cache.swa_offsets[:-1],128,1,0,out_indices=filled)
        if not torch.equal(actual,indices.masked_fill(~valid,marker)) or not torch.equal(lens,length):
            raise ValueError(("R7 reference window write bounds",marker))


def install():
    from sglang.srt.layers.attention import deepseek_v4_backend as mod
    cls=mod.DeepseekV4AttnBackend
    original=cls._build_sparse_prefill_chunk_cache

    @wraps(original)
    def wrapped(self,forward_batch,core_attn_metadata,*,num_qo_tokens):
        def parent():
            return original(self,forward_batch,core_attn_metadata,num_qo_tokens=num_qo_tokens)
        if not cp8_r7.enabled:
            return parent()
        result=build(mod,self,forward_batch,core_attn_metadata,num_qo_tokens)
        if result is None:
            return parent()
        if cp8_fusion.audit:
            expected=parent()
            for name,value in vars(expected).items():
                actual=getattr(result,name)
                if isinstance(actual,torch.Tensor) and actual.data_ptr()%256:
                    raise ValueError(("R7 metadata alignment",name))
                if name=="c0_combined_indices":
                    audit_window(expected,actual)
                    continue
                if isinstance(value,torch.Tensor):
                    if (actual.dtype!=value.dtype or actual.device!=value.device or
                            not torch.equal(actual,value)):
                        info=None
                        if actual.shape==value.shape and value.ndim==2:
                            bad=(actual!=value).nonzero()
                            if len(bad):
                                i,j=bad[0].tolist()
                                info=(len(bad),i,j,[(x[i,:8].tolist(),x[i,-8:].tolist(),int(x[i,j]))
                                                     for x in (value,actual)])
                        raise ValueError(("R7 metadata",name,value.shape,actual.shape,info))
                elif value!=actual:
                    raise ValueError(("R7 cache field",name,value,actual))
        cp8_r7.hits.append("single_meta")
        return result
    cls._build_sparse_prefill_chunk_cache=wrapped

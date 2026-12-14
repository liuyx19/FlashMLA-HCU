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
            STRIDE:tl.constexpr, ROWS:tl.constexpr):
    pid = tl.program_id(0)
    seq = tl.load(SEQ).to(tl.int32)
    ext = tl.load(EXT).to(tl.int32)
    start = tl.load(START).to(tl.int32)
    real = tl.maximum(0, (ext + 7 - (RANK + 8 - start % 8) % 8) // 8)
    gather = tl.minimum(seq, ext + 127)
    first = seq - gather
    if pid == 0:
        tl.store(OUT, seq)
        tl.store(OUT+1, 0)
        tl.store(OUT+2, N)
        tl.store(OUT+3, first)
        tl.store(OUT+4, gather)
        tl.store(OUT+5, 0)
        tl.store(OUT+6, gather)
        tl.store(OUT+7, real)
    # Coalesced request-table reads and one indirect page lookup per token.
    if pid < tl.cdiv(TOTAL, 128):
        i = pid*128 + tl.arange(0,128)
        req = tl.load(REQ).to(tl.int64)
        tid = tl.load(TOK+req*STRIDE+first+i,i<TOTAL,other=0)
        swa = tl.load(MAP+tid.to(tl.int64),i<TOTAL,other=0)
        tl.store(OUT+8+N+i,swa,i<TOTAL)
    if pid < tl.cdiv(N, ROWS):
        r = pid*ROWS + tl.arange(0,ROWS)
        pos = tl.load(POS+r,(r<real)&(r<N),other=0).to(tl.int32)-1
        length = tl.minimum(pos+1,128)
        tl.store(OUT+8+r,pos,r<N)
        tl.store(OUT+8+N+TOTAL+r,length,r<N)
        j = tl.arange(0,128)[None,:]
        idx = (pos+1-length-first)[:,None]+j
        # The active HCU combine operator zero-pads unused C0 columns.
        tl.store(OUT+8+2*N+TOTAL+r[:,None]*128+j,
                 tl.where(j<length[:,None],idx,0),r[:,None]<N)


def build(mod, backend, batch, core, n):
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
    out=torch.empty(8+130*n+total,device=seq.device,dtype=torch.int32)
    grid=(max(triton.cdiv(n,8),triton.cdiv(total,128)),)
    cp8_r6.fast(_single,grid,(*tensors,out,n,total,rank,tok.stride(0),8),8,num_warps=4)
    compact=backend.is_dsv41 and mod._use_dsv41_compact_sparse_prefill_workspace(batch)
    return mod.SparsePrefillChunkCache(
        num_reqs=1,num_qo_tokens=n,max_seq_len=length,swa_window_size=128,
        swa_page_size=pool.get_swa_key_page_size(),seq_lens=out[:1],
        query_start_loc=out[1:3],query_pos=out[8:8+n],swa_token_ids=out[8+n:8+n+total],
        swa_first_pos=out[3:4],swa_gather_lens=out[4:5],swa_offsets=out[5:7],
        real_query_seq_lens=out[7:8],compact_seq_lens_cpu=(length,) if compact else None,
        c0_combined_indices=out[8+2*n+total:].view(n,128),
        c0_combined_lens=out[8+n+total:8+2*n+total])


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

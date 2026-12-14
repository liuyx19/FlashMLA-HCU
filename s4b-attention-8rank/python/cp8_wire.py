"""Fused CP8 page metadata for R7 paged SWA. No input-derived state is reused."""
import torch
import triton
import triton.language as tl
import cp8_fusion
import cp8_r6
import cp8_r7


@triton.jit
def _prepare(POS, ORIG, CUR, LOCAL, HALO, P, WIRE,
             RANK:tl.constexpr, OWNER:tl.constexpr, EXTENT:tl.constexpr,
             HIST:tl.constexpr, PAGE:tl.constexpr, BLOCK:tl.constexpr):
    i = tl.program_id(0)*BLOCK + tl.arange(0,BLOCK)
    pages = tl.cdiv(EXTENT//8,PAGE)
    stride = (pages + (HIST>0))*PAGE
    curr = (i%8)*stride + i//8
    tl.store(CUR+i,curr,i<EXTENT)
    row = i<EXTENT//8
    tl.store(LOCAL+i,i,row)
    tl.store(P+i,tl.load(POS+8*i+RANK,row,other=0),row)
    tl.store(HALO+i,i+pages*PAGE,i<HIST)
    j = tl.maximum(0,i-HIST)
    idx = tl.where(i<HIST,i+pages*PAGE+OWNER*stride,(j%8)*stride+j//8)
    valid = i<EXTENT+HIST
    id0 = tl.load(ORIG+i,valid,other=-1)
    tl.store(WIRE+i,tl.where(id0<0,-1,idx),valid)


def prepare(positions, original, rank, owner, extent, history, page):
    if (not cp8_r7.enabled or not cp8_r7.options.get("CP8_R7_WIRE")
            or extent%8 or extent<8 or history<0 or original.shape!=(history+extent,)
            or positions.shape!=(extent,) or not original.is_contiguous() or not positions.is_contiguous()
            or original.dtype not in (torch.int32,torch.int64)
            or positions.dtype not in (torch.int32,torch.int64)
            or original.device!=positions.device or torch.cuda.is_current_stream_capturing()):
        return None
    dev=positions.device
    rows=extent//8
    def empty(n):
        return torch.empty(n,dtype=torch.int32,device=dev)
    current,local,halo=empty(extent),empty(rows),empty(history)
    p=torch.empty(rows,dtype=positions.dtype,device=dev)
    wire=torch.empty_like(original)
    args=positions,original,current,local,halo,p,wire,rank,owner,extent,history,page,256
    cp8_r6.fast(_prepare,(triton.cdiv(extent+history,256),),args,7,num_warps=4)
    if cp8_fusion.audit:
        pg=(rows+page-1)//page
        stride=(pg+int(history>0))*page
        logical=torch.arange(extent,device=dev,dtype=torch.int32)
        cur=(logical%8)*stride+logical//8
        loc=torch.arange(rows,device=dev,dtype=torch.int32)
        h=torch.arange(history,device=dev,dtype=torch.int32)+pg*page
        merged=torch.cat((h+owner*stride,cur)).to(original.dtype)
        merged.masked_fill_(original<0,-1)
        for a,b in zip((current,local,halo,p,wire),(cur,loc,h,positions[rank::8],merged)):
            if not torch.equal(a,b):
                raise ValueError(("CP8 wire metadata",extent,rank,owner,history))
    cp8_r7.hits.append("wire")
    return current,local,halo,p,wire

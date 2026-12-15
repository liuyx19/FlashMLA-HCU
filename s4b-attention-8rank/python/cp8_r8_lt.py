"""Large scaled INT8 expansion with explicit BF16 rotary processing."""
import torch
import triton
import cp8_query
import cp8_r8 as r8
import cp8_fusion


def project(a,b,sa,sb,positions,table,ops):
    t=len(a)
    if (not 1026<=t<=4096 or a.shape!=(t,1280) or b.shape!=(32768,1280) or
            a.dtype!=torch.int8 or b.dtype!=torch.int8 or sa.dtype!=torch.float32 or
            sb.dtype!=torch.float32 or sa.numel()!=t or sb.numel()!=32768 or
            positions.dtype!=torch.int64 or positions.shape!=(t,) or
            table.dtype!=torch.complex64 or table.ndim!=2 or table.shape[1]!=32 or
            not all(x.device==a.device and x.is_contiguous() for x in (a,b,sa,sb,positions,table)) or
            torch.cuda.is_current_stream_capturing()):
        return None
    try:
        out=ops.blaslt_scaled_mm(a,b,scale_a=sa,scale_b=sb,out_dtype=torch.bfloat16,bias=None)
    except NotImplementedError:
        return None
    assert out.shape==(t,32768) and out.is_contiguous() and out.dtype==torch.bfloat16
    real=torch.view_as_real(table)
    cp8_query.rotary[(t,4)](out,positions,real,16,num_warps=4,num_stages=1,enable_fp_fusion=False)
    if cp8_fusion.audit:
        z=torch.empty_like(out)
        bm,bn=(256,128) if t>=3072 else (128,256)
        cp8_query.expand[(triton.cdiv(t,bm)*(32768//bn),)](
            a,b,sa,sb,z,positions,real,t,bm,bn,64,True,2,2,num_warps=8,num_stages=2)
        if not torch.equal(z.view(torch.int16),out.view(torch.int16)):
            raise ValueError(("R8 Lt Q",t,int((z!=out).sum())))
    r8.hits.append("lt_qb")
    return out

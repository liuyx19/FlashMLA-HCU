"""Specialize the normal Lightop per-row kernel for recurring CP8 layouts."""
from functools import wraps
import torch
import triton
import cp8_r6
import cp8_r7
import cp8_fusion


def install():
    import lightop.quant.int8 as quant
    from lightop._lmslim_native.layers.gemm.int8_utils import _per_token_quant_int8
    original=quant._per_token_quant_int8_triton

    @wraps(original)
    def launch(x):
        if (not cp8_r7.enabled or x.ndim!=2 or x.shape[1] not in (1280,5120,8192)
                or x.dtype!=torch.bfloat16 or not x.is_cuda or not x.is_contiguous()
                or not 1<=len(x)<=4096 or torch.cuda.is_current_stream_capturing()):
            return original(x)
        m,n=x.shape
        result=torch.empty_like(x,dtype=torch.int8)
        scales=torch.empty((m,1),device=x.device,dtype=torch.float32)
        hip=cp8_r7.options.get("CP8_R7_QUANT")=="hip"
        if hip:
            if x.data_ptr()%8:
                return original(x)
            rc=cp8_r7.library("quant","r7_quant",3,2)(
                x.data_ptr(),result.data_ptr(),scales.data_ptr(),m,n,
                torch.cuda.current_stream(x.device).cuda_stream)
            if rc:
                raise RuntimeError(("R7 per-row HIP",m,n,rc))
        else:
            block=triton.next_power_of_2(n)
            cp8_r6.fast(_per_token_quant_int8,(m,),
                        (x,result,scales,x.stride(0),result.stride(0),n,block),3,
                        num_warps=min(block//256,8),num_stages=1)
        if cp8_fusion.audit:
            q,s=original(x)
            if not torch.equal(q,result) or not torch.equal(s.view(torch.int32),scales.view(torch.int32)):
                raise ValueError(("R7 per-row quantization",m,n))
        cp8_r7.hits.append(("hip_quant_" if hip else "quant_")+str(n))
        return result,scales

    quant._per_token_quant_int8_triton=launch

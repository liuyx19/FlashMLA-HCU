"""Call the existing LightOP ABI with allocated quantization workspace."""
import torch
import lightop
import cp8_r7
import cp8_r8 as r8
import cp8_fusion
from sglang.srt.layers.fused_rms_quant import Int8PerTokenInput


def install(cls):
    old=cls._normalize_q_lora
    if cls.__dict__.get("_r8_rms_installed",False):
        return
    def normalized(self,x):
        if (not r8.active or x.ndim!=2 or x.shape[1]!=1280 or not x.is_cuda
                or not 1<=len(x)<=4096 or x.dtype!=torch.bfloat16
                or not self.fused_rmsnorm_int8_operand or self.fused_rmsnorm_fp8_operand
                or self.fused_rmsnorm_fake_quant or torch.cuda.is_current_stream_capturing()
                or (r8.options["CP8_R8_RMS"]=="tail" and len(x)>16)):
            return old(self,x)
        w=self.q_norm.weight
        eps=self.q_norm.variance_epsilon
        if (w.shape!=(1280,) or w.dtype!=x.dtype or not w.is_contiguous()
                or w.device!=x.device or x.data_ptr()%16 or w.data_ptr()%16 or not 0<eps<1):
            return old(self,x)
        y=x.contiguous()
        q=cp8_r7.empty("rms_q",y.shape,y.device,torch.int8)
        scale=cp8_r7.empty("rms_s",(len(y),1),y.device,torch.float32)
        if cp8_fusion.audit:
            z,ref=old(self,y.clone())
        lightop.op.rms_norm_dynamic_per_token_quant_sglang(
            q,y,w,scale,eps,None,True,-1.,None,None,True,None)
        if cp8_fusion.audit:
            if (not torch.equal(y.view(torch.int16),z.view(torch.int16)) or
                    not torch.equal(q,ref.q) or
                    not torch.equal(scale.view(torch.int32),ref.scale.view(torch.int32))):
                raise ValueError("R8 normalized operand")
        r8.hits.append("rms")
        return y,Int8PerTokenInput(x=y,q=q,scale=scale)
    cls._r8_rms_installed=True
    cls._normalize_q_lora=normalized

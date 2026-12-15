"""Specialize WqB for the single wavefront-sized query tail."""
import torch
import cp8_fusion
import cp8_r6
import cp8_r8 as r8
import cp8_query
from lightop.quant import per_token_quant_int8


def install(cls):
    from sglang.srt.layers.fused_rms_quant import Int8PerTokenInput
    old = cls._compute_q_b
    if getattr(old, "_r8", False):
        return

    def query(self, q, positions, q_out=None):
        raw = q
        pre = isinstance(raw, Int8PerTokenInput)
        if pre:
            q = raw.x
        if not r8.active or not isinstance(q, torch.Tensor) or not 1 <= len(q) <= 16:
            return old(self, raw, positions, q_out)
        layer = self.wq_b
        w, sw = layer.weight, layer.weight_scale
        t = len(q)
        table = self.freqs_cis
        if cp8_fusion.audit and torch.distributed.get_rank()==0:
            print("R8Q",cls,type(raw),q.shape,q.stride(),w.shape,w.stride(),sw.shape,
                  positions.dtype,positions.stride(),table.shape,table.dtype,
                  q_out is not None,self.q_head_norm,flush=True)
        if (q.shape != (t,1280) or q.dtype != torch.bfloat16 or not q.is_contiguous()
                or q_out is not None or self.q_head_norm or self.n_local_heads != 64
                or self.head_dim != 512 or self.qk_rope_head_dim != 64
                or layer.bias is not None or w.shape != (1280,32768) or w.dtype != torch.int8
                or w.stride() != (1,1280) or sw.dtype != torch.float32 or sw.numel() != 32768
                or not sw.is_contiguous() or positions.shape != (t,) or positions.dtype != torch.int64
                or not positions.is_contiguous() or not table.is_contiguous()
                or table.dtype != torch.complex64 or table.shape[1:] != (32,)
                or torch.cuda.is_current_stream_capturing()):
            r8.hits.append("q_layout")
            return old(self, raw, positions, q_out)
        a, sx = (raw.q,raw.scale) if pre else per_token_quant_int8(q)
        if (not a.is_contiguous() or a.shape!=q.shape or a.dtype!=torch.int8 or
                not sx.is_contiguous() or sx.numel()!=t or sx.dtype!=torch.float32):
            return old(self, raw, positions, q_out)
        out=None
        if r8.options.get("CP8_R8_DUAL"):
            from cp8_r8_index import take
            out=take(self,raw,positions)
        if out is not None:
            pass
        elif r8.options["CP8_R8_Q"]=="hip":
            from cp8_r8_proj import small
            out=small(a,w.t(),sx,sw,3,positions,table).view(t,64,512)
        else:
            out = q.new_empty((t,64,512))
            args = (a,w.t(),sx,sw,out,positions,torch.view_as_real(table),t,32,128,64,True,0,2)
            cp8_r6.fast(cp8_query.expand,(256,),args,7,num_warps=4,num_stages=2)
        if cp8_fusion.audit:
            ref = old(self,raw,positions,q_out)
            if not torch.equal(out.view(torch.int16), ref.view(torch.int16)):
                raise ValueError(("small Q",t,int((out!=ref).sum()),
                                  int((out[...,:448]!=ref[...,:448]).sum())))
        r8.hits.append("q_rot")
        return out
    query._r8 = True
    cls._compute_q_b = query

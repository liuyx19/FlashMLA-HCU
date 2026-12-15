"""Reuse Q quantization only within its original normalization and projection."""
import torch
from contextvars import ContextVar
import cp8_fusion
import cp8_r8 as r8
from cp8_r8_proj import eligible
from sglang.srt.layers.fused_rms_quant import Int8PerTokenInput
from sglang.srt.layers.quantization.compressed_tensors import quant_ops

operand = ContextVar("r8_index_operand",default=None)
joint = ContextVar("r8_joint_query",default=None)


def launch(layer,pair,slot):
    q,w,a,s=layer.wq_b,layer.indexer.wq_b,pair.q,pair.scale
    p,table=slot["positions"],layer.freqs_cis
    t=len(a)
    if (not 1<=t<=16 or a.shape!=(t,1280) or s.numel()!=t or layer.q_head_norm
            or not eligible(w,1280,4096) or not eligible(q,1280,32768)
            or a.dtype!=torch.int8 or s.dtype!=torch.float32 or a.data_ptr()%8
            or not a.is_contiguous() or not s.is_contiguous()
            or not isinstance(p,torch.Tensor) or p.dtype!=torch.int64 or p.shape!=(t,)
            or not p.is_contiguous() or table.dtype!=torch.complex64
            or not table.is_contiguous() or table.shape[1:]!=(32,)
            or layer.n_local_heads!=64 or layer.head_dim!=512 or layer.qk_rope_head_dim!=64
            or any(x.device!=a.device for x in (p,s,table,q.weight,w.weight))):
        return
    y=a.new_empty((t,64,512),dtype=torch.bfloat16)
    z=a.new_empty((t,4096),dtype=torch.bfloat16)
    rc=r8.library("dual","r8_dual",10,2)(
        a.data_ptr(),q.weight.data_ptr(),s.data_ptr(),q.weight_scale.data_ptr(),
        y.data_ptr(),p.data_ptr(),table.data_ptr(),w.weight.data_ptr(),w.weight_scale.data_ptr(),
        z.data_ptr(),t,int(r8.options["CP8_R8_DUAL"]),torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(("dual",rc))
    slot.update(query=y,index=z,owner=layer,pair=pair)


def take(layer,raw,pos):
    d=joint.get()
    if (not d or d.get("owner") is not layer or d.get("pair") is not raw
            or d["positions"] is not pos or "query" not in d):
        return None
    r8.hits.append("dual_q")
    return d.pop("query")


def install(layer):
    cls = type(layer)
    norm = cls._normalize_q_lora
    idx = getattr(layer,"indexer",None)
    if idx is None or getattr(idx,"wq_b",None) is None:
        return
    if not getattr(norm,"_r8_share",False):
        run = cls.forward
        def scoped(self,*args,**kwargs):
            if (not r8.active or self.indexer is None or
                    (r8.options["CP8_R8_INDEX"]=="tail" and
                     len(kwargs["x"] if "x" in kwargs else args[0])>16)):
                return run(self,*args,**kwargs)
            token=operand.set(False)
            dual=r8.options.get("CP8_R8_DUAL")
            if dual:
                pos=kwargs.get("positions",args[1] if len(args)>1 else None)
                before=joint.set({"positions":pos})
            try:
                return run(self,*args,**kwargs)
            finally:
                if dual:
                    joint.reset(before)
                operand.reset(token)
        cls.forward=scoped
        def normalize(self,x):
            y, pair = norm(self,x)
            if (r8.active and operand.get() is not None and self.indexer is not None and isinstance(pair,Int8PerTokenInput)
                    and (r8.options["CP8_R8_INDEX"]!="tail" or len(y)<=16)
                    and pair.x is y and 1<=len(y)<=4096
                    and not torch.cuda.is_current_stream_capturing()):
                operand.set((id(self.indexer.wq_b),pair))
                if joint.get() is not None:
                    launch(self,pair,joint.get())
            return y,pair
        normalize._r8_share=True
        cls._normalize_q_lora=normalize
    linear = type(idx.wq_b)
    old = linear.forward
    if linear.__dict__.get("_r8_index_installed",False):
        return
    def forward(self,*args,**kwargs):
        if not r8.active or len(args)!=1 or kwargs:
            return old(self,*args,**kwargs)
        x=args[0]
        data=operand.get()
        if not data or data[0]!=id(self) or not eligible(self,1280,4096):
            return old(self,x)
        pair=data[1]
        if (not isinstance(x,torch.Tensor) or not 1<=len(x)<=len(pair.x)
                or x.data_ptr()!=pair.x.data_ptr() or x.stride()!=pair.x.stride()
                or x.shape[1:]!=pair.x.shape[1:] or x.device!=pair.x.device):
            r8.hits.append("index_view")
            return old(self,x)
        a,s=pair.q,pair.scale
        if len(x)!=len(a):
            a,s=a[:len(x)],s[:len(x)]
        if (a.dtype!=torch.int8 or s.dtype!=torch.float32 or x.dtype!=torch.bfloat16
                or a.shape!=(len(x),1280) or s.numel()!=len(x) or not a.is_contiguous()
                or not s.is_contiguous() or not x.is_contiguous()):
            return old(self,x)
        mode=r8.options["CP8_R8_INDEX"]
        if mode=="small" and len(x)>16:
            return old(self,x)
        d=joint.get()
        if len(data)==3:
            z=data[2][:len(x)]
            r8.hits.append("front_index")
        elif d and d.get("pair") is pair and "index" in d:
            z=d.pop("index")[:len(x)]
            r8.hits.append("dual_index")
        elif len(x)<=16 and mode in ("hip","tail") and a.data_ptr()%8==0:
            z=x.new_empty((len(x),4096))
            rc=r8.library("joint","r8_index",5,1)(
                a.data_ptr(),self.weight.data_ptr(),s.data_ptr(),self.weight_scale.data_ptr(),
                z.data_ptr(),len(x),torch.cuda.current_stream().cuda_stream)
            if rc:
                raise RuntimeError(("R8 Indexer",rc))
        elif len(x)<=16:
            z=quant_ops.triton_scaled_mm(a,self.weight,s,self.weight_scale,x.dtype)
        else:
            z=quant_ops.blaslt_scaled_mm(a,self.weight.t(),scale_a=s,scale_b=self.weight_scale,
                                         out_dtype=x.dtype,bias=None)
        if cp8_fusion.audit:
            from lightop.quant import per_token_quant_int8
            q,scale=per_token_quant_int8(x)
            ref,bias=old(self,x)
            if (not torch.equal(a,q) or not torch.equal(s.view(torch.int32),scale.view(torch.int32))
                    or bias is not None or not torch.equal(z.view(torch.int16),ref.view(torch.int16))):
                raise ValueError(("R8 Indexer input",len(a),int((z!=ref).sum())))
        r8.hits.append("index_q")
        return z,None
    linear._r8_index_installed=True
    linear.forward=forward

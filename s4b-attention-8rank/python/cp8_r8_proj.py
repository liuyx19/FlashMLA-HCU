"""Local W8A8 projections only. Unsupported tensor-parallel cases use the caller."""
import ctypes
import hashlib
from functools import lru_cache
import torch
import cp8_r7
import cp8_r8 as r8
import cp8_fusion
from lightop.quant import per_token_quant_int8
from sglang.srt.layers.quantization.compressed_tensors import quant_ops


@lru_cache(None)
def library():
    path = cp8_r7.build/"libr8_tail.so"
    r8.hashes["tail"] = hashlib.sha256(path.read_bytes()).hexdigest()
    fn = ctypes.CDLL(str(path)).r8_tail
    fn.argtypes = [ctypes.c_void_p]*7 + [ctypes.c_int]*3 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def small(a,w,sx,sw,cfg,positions=None,table=None):
    z = a.new_empty((len(a),len(w)),dtype=torch.bfloat16)
    rc = library()(a.data_ptr(),w.data_ptr(),sx.data_ptr(),sw.data_ptr(),z.data_ptr(),
                  positions.data_ptr() if positions is not None else None,
                  table.data_ptr() if table is not None else None,
                  len(a),w.shape[1],cfg,torch.cuda.current_stream(a.device).cuda_stream)
    if rc:
        raise RuntimeError(("tail",rc))
    return z


def eligible(linear,k,n):
    w = linear.weight
    sw = getattr(linear,"weight_scale",None)
    return (w.dtype==torch.int8 and w.shape==(k,n) and w.stride()==(1,k)
            and w.data_ptr()%8==0 and sw is not None and sw.is_contiguous()
            and sw.numel()==n and sw.dtype==torch.float32 and linear.bias is None
            and getattr(getattr(linear,"scheme",None),"w8a8_strategy",None)==1
            and not torch.cuda.is_current_stream_capturing())


def split_input(layer,x,overlap,batch):
    if (not r8.active or not overlap or not layer.is_dsv41 or not layer.fuse_wqa_wkv
            or not batch.forward_mode.is_extend_without_speculative()
            or not batch.forward_mode.is_context_parallel_extend()
            or not isinstance(x,torch.Tensor) or x.dtype!=torch.bfloat16
            or not 1<=len(x)<=16 or x.shape!=(len(x),5120)
            or layer.q_lora_rank!=1280 or not x.is_contiguous() or x.data_ptr()%8
            or not eligible(layer.wqkv_a,5120,1792)):
        return None
    from sglang.kernels.ops.attention.dsv4.unified_kv_kernels.env_gate import is_unified_kv_triton
    from sglang.srt.models.deepseek_v4 import dsa_use_prefill_cp
    if is_unified_kv_triton() or not dsa_use_prefill_cp(batch):
        return None
    t=len(x)
    a=cp8_r7.empty("qa8",x.shape,x.device,torch.int8)
    sx=cp8_r7.empty("qa8_s",(t,1),x.device,torch.float32)
    out=x.new_empty((t*1792,))
    op=layer.wqkv_a
    rc=r8.library("split","r8_input",6,1)(
        x.data_ptr(),a.data_ptr(),sx.data_ptr(),op.weight.data_ptr(),op.weight_scale.data_ptr(),
        out.data_ptr(),t,torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(("R8 split",rc))
    q,kv=out[:t*1280].view(t,1280),out[t*1280:].view(t,512)
    if cp8_fusion.audit:
        ref,_=op(x)
        if not torch.equal(torch.cat((q,kv),1).view(torch.int16),ref.view(torch.int16)):
            raise ValueError("R8 split projected Q and KV")
    r8.hits.append("qa_split")
    return q,kv


def install(layer):
    qa = r8.options.get("CP8_R8_QA")
    ob = r8.options.get("CP8_R8_OB")
    if qa and qa!="split" and getattr(layer,"wqkv_a",None) is not None:
        hook_qa(type(layer.wqkv_a),qa)
    if ob:
        hook_ob(type(layer),ob)
    if ob=="joint":
        import cp8_r8_joint
        cp8_r8_joint.install()


def hook_qa(cls,mode):
    prev = cls.forward
    if cls.__dict__.get("_r8_qa_installed",False):
        return

    def qa(self,*args,**kwargs):
        if not r8.active or len(args)!=1 or kwargs:
            return prev(self,*args,**kwargs)
        x=args[0]
        if (not isinstance(x,torch.Tensor)
                or x.ndim!=2 or not 1<=len(x)<=4096 or x.shape[1]!=5120
                or x.dtype!=torch.bfloat16 or not x.is_contiguous()
                or not eligible(self,5120,1792)):
            return prev(self,x)
        if len(x)>16:
            if r8.options.get("CP8_R8_DIRECT") not in ("qa","both"):
                return prev(self,x)
            a,sx=per_token_quant_int8(x)
            out=quant_ops.triton_scaled_mm(a,self.weight,sx,self.weight_scale,x.dtype)
            if cp8_fusion.audit:
                ref,bias=prev(self,x)
                if bias is not None or not torch.equal(out.view(torch.int16),ref.view(torch.int16)):
                    raise ValueError(("R8 direct WqA",len(a),int((out!=ref).sum())))
            r8.hits.append("direct_qa")
            return out,None
        if mode=="joint" and not x.data_ptr()%8:
            a=cp8_r7.empty("qa8",x.shape,x.device,torch.int8)
            sx=cp8_r7.empty("qa8_s",(len(x),1),x.device,torch.float32)
            out=x.new_empty((len(x),1792))
            rc=r8.library("joint","r8_input",6,1)(
                x.data_ptr(),a.data_ptr(),sx.data_ptr(),self.weight.data_ptr(),
                self.weight_scale.data_ptr(),out.data_ptr(),len(x),torch.cuda.current_stream().cuda_stream)
            if rc:
                raise RuntimeError(("R8 native input",rc))
            if cp8_fusion.audit:
                ref_q,ref_s=per_token_quant_int8(x)
                if not torch.equal(ref_q,a) or not torch.equal(ref_s.view(torch.int32),sx.view(torch.int32)):
                    raise ValueError("joint WqA input quantization")
        elif mode=="joint":
            return prev(self,x)
        else:
            a,sx = per_token_quant_int8(x)
            out = small(a,self.weight.t(),sx,self.weight_scale,int(mode))
        if cp8_fusion.audit:
            ref,bias = prev(self,x)
            if bias is not None or not torch.equal(out.view(torch.int16),ref.view(torch.int16)):
                raise ValueError("R8 WqA")
        r8.hits.append("qa")
        return out,None

    cls._r8_qa_installed=True
    cls.forward=qa


def hook_ob(cls,mode):
    from scnet_module_replay_entry import FusedProjectionInput
    prev = cls._project_wo_b
    if getattr(prev,"_r8_ob",False):
        return

    def output(self,o,defer_all_reduce=False):
        if mode=="joint":
            if r8.active and getattr(o,"_r8_owner",None)==id(self.wo_b):
                if cp8_fusion.audit:
                    ref=prev(self,o,defer_all_reduce)
                    if not torch.equal(o._r8_out.view(torch.int16),ref.view(torch.int16)):
                        raise ValueError(("joint WoB",len(o.quantized),int((o._r8_out!=ref).sum())))
                r8.hits.append("joint_ob")
                return o._r8_out
            if (r8.options.get("CP8_R8_DIRECT") not in ("ob","both")
                    or not isinstance(o,FusedProjectionInput) or len(o.quantized)<=16):
                return prev(self,o,defer_all_reduce)
        if (not r8.active or not isinstance(o,FusedProjectionInput)
                or self.attn_tp_size!=1 or defer_all_reduce or o.dtype!=torch.bfloat16
                or o.quantized.ndim!=2 or o.quantized.shape[1]!=8192
                or not o.quantized.is_contiguous() or o.quantized.dtype!=torch.int8
                or not o.scales.is_contiguous() or o.scales.dtype!=torch.float32
                or o.scales.numel()!=len(o.quantized) or not eligible(self.wo_b,8192,5120)):
            return prev(self,o,defer_all_reduce)
        a,sx = o.quantized,o.scales
        w,sw = self.wo_b.weight,self.wo_b.weight_scale
        if mode=="hip" and 1<=len(a)<=16:
            y=small(a,w.t(),sx,sw,1)
        elif mode=="tail" and len(a)>16:
            return prev(self,o,defer_all_reduce)
        else:
            y=quant_ops.triton_scaled_mm(a,w,sx,sw,torch.bfloat16)
        if cp8_fusion.audit:
            ref=prev(self,o,defer_all_reduce)
            if not torch.equal(y.view(torch.int16),ref.view(torch.int16)):
                raise ValueError("R8 WoB")
        r8.hits.append("ob")
        return y

    output._r8_ob=True
    cls._project_wo_b=output

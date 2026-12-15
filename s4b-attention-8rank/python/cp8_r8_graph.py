"""Stable scratch only. Each execution replaces all external pointers on the launch stream."""
import torch
import lightop
import cp8_r8 as r8


class Front:
    def __init__(self,x,eps,indexed,local):
        t=self.t=len(x)
        self.eps=eps
        self.stream=torch.cuda.current_stream(x.device).cuda_stream
        self.desc=x.new_empty(8,dtype=torch.int64)
        self.weight=x.new_empty(1280)
        self.a=x.new_empty(x.shape,dtype=torch.int8)
        self.s=x.new_empty((t,1),dtype=torch.float32)
        self.qkv=x.new_empty(t*1792)
        self.q=self.qkv[:t*1280].view(t,1280)
        self.split_kv=self.qkv[t*1280:].view(t,512)
        self.merged=x.new_empty((t,1792)) if local else None
        self.kv=self.merged if local else self.split_kv
        self.y=x.new_empty((t,1280),dtype=torch.int8)
        self.sy=torch.empty_like(self.s)
        self.head=x.new_empty((t,64,512))
        self.index=x.new_empty((t,4096)) if indexed else None
        self.stage=r8.library("front","r8_stage",14,1)
        self.proja=r8.library("front","r8_project_a",4,1)
        self.projb=r8.library("front","r8_project_b",5,1)
        self.graph=None
        self.ptrs=(self.desc.data_ptr(),self.weight.data_ptr(),self.a.data_ptr(),self.s.data_ptr())
        self.bytes=sum(x.untyped_storage().nbytes() for x in
                       (self.desc,self.weight,self.a,self.s,self.qkv,self.merged,self.y,self.sy,self.head,self.index)
                       if x is not None)

    def bind(self,x,wa,sa,wb,sb,wi,si,positions,freq,norm):
        rc=self.stage(x.data_ptr(),wa.data_ptr(),sa.data_ptr(),wb.data_ptr(),sb.data_ptr(),
                      wi.data_ptr() if wi is not None else None,si.data_ptr() if si is not None else None,
                      positions.data_ptr(),freq.data_ptr(),norm.data_ptr(),*self.ptrs,self.t,self.stream)
        if rc:
            raise RuntimeError(("dynamic front inputs",rc))

    def compute(self):
        s=torch.cuda.current_stream().cuda_stream
        rc=self.proja(self.desc.data_ptr(),self.a.data_ptr(),self.s.data_ptr(),self.qkv.data_ptr(),self.t,s)
        if rc:
            raise RuntimeError(("indirect QA",rc))
        if self.merged is not None:
            # The non-CP KV writer consumes the original unsplit WqA projection.
            torch.cat((self.q,self.split_kv),dim=1,out=self.merged)
        lightop.op.rms_norm_dynamic_per_token_quant_sglang(
            self.y,self.q,self.weight,self.sy,self.eps,None,True,-1.,None,None,True,None)
        rc=self.projb(self.desc.data_ptr(),self.y.data_ptr(),self.sy.data_ptr(),self.head.data_ptr(),
                      self.index.data_ptr() if self.index is not None else None,self.t,s)
        if rc:
            raise RuntimeError(("indirect QB",rc))

    def capture(self):
        # capture_begin avoids the allocator empty_cache in torch.cuda.graph.
        self.capture_stream=torch.cuda.Stream(device=self.q.device)
        with torch.cuda.stream(self.capture_stream):
            g=torch.cuda.CUDAGraph()
            g.capture_begin(capture_error_mode="thread_local")
            try:
                self.compute()
            finally:
                g.capture_end()
        self.graph=g


programs={}


def start(layer,x,p,batch,q_out):
    if r8.options.get("CP8_R8_FRONT_TRACE") and r8.active:
        import cp8_fusion
        if cp8_fusion.audit and torch.distributed.get_rank()==0:
            from sglang.srt.models.deepseek_v4 import dsa_use_prefill_cp
            print("FRONT_ENTRY",len(p),batch.forward_mode,
                  dsa_use_prefill_cp(batch),type(x),p.shape,p.dtype,q_out is not None,
                  batch.attn_cp_metadata is not None,flush=True)
    if (not r8.active or not isinstance(x,torch.Tensor) or not 1<=len(x)<=16
            or q_out is not None or not layer.is_dsv41 or not layer.fuse_wqa_wkv
            or not layer.fused_rmsnorm_int8_operand or layer.fused_rmsnorm_fp8_operand
            or layer.fused_rmsnorm_fake_quant or not batch.forward_mode.is_context_parallel_extend()
            or not batch.forward_mode.is_extend_without_speculative() or layer.q_lora_rank!=1280
            or x.shape!=(len(x),5120) or x.dtype!=torch.bfloat16 or not x.is_contiguous()
            or p.dtype!=torch.int64 or p.shape!=(len(x),) or not p.is_contiguous()
            or layer.q_head_norm or layer.n_local_heads!=64 or layer.head_dim!=512
            or layer.qk_rope_head_dim!=64 or x.data_ptr()%8
            or torch.cuda.is_current_stream_capturing()):
        return None
    from cp8_r8_proj import eligible
    from sglang.kernels.ops.attention.dsv4.unified_kv_kernels.env_gate import is_unified_kv_triton
    from sglang.srt.models.deepseek_v4 import dsa_use_prefill_cp
    from sglang.srt.layers.fused_rms_quant import Int8PerTokenInput
    from cp8_r8_index import operand
    import cp8_r7
    import cp8_fusion
    local=not dsa_use_prefill_cp(batch)
    if is_unified_kv_triton() or (local and r8.options.get("CP8_R8_FRONT_LOCAL")!="1"):
        if r8.options.get("CP8_R8_FRONT_TRACE"):
            r8.hits.append("front_kv_layout")
        return None
    a,b=layer.wqkv_a,layer.wq_b
    idx=layer.indexer
    op=getattr(idx,"wq_b",None)
    table,norm,eps=layer.freqs_cis,layer.q_norm.weight,layer.q_norm.variance_epsilon
    if (not eligible(a,5120,1792) or not eligible(b,1280,32768)
            or norm.shape!=(1280,) or not norm.is_contiguous() or norm.dtype!=x.dtype
            or table.shape[1:]!=(32,) or table.dtype!=torch.complex64 or not table.is_contiguous()
            or not 0<eps<1 or (idx is not None and (op is None or operand.get() is None
                                                   or not eligible(op,1280,4096)))
            or any(t.device!=x.device for t in (a.weight,b.weight,norm,p,table))
            or (op is not None and op.weight.device!=x.device)):
        if r8.options.get("CP8_R8_FRONT_TRACE"):
            r8.hits.append("front_projection_layout")
        return None
    key=(x.device,len(x),eps,op is not None,local,torch.cuda.current_stream().cuda_stream)
    graph=programs.get(key)
    if graph is None:
        graph=Front(x,eps,op is not None,local)
        programs[key]=graph
        for name in ("desc","weight","a","s","qkv","merged","y","sy","head","index"):
            tensor=getattr(graph,name)
            if tensor is not None:
                cp8_r7.workspace[("r8_front",key,name)]=tensor
    graph.bind(x,a.weight,a.weight_scale,b.weight,b.weight_scale,
               op.weight if op is not None else None,op.weight_scale if op is not None else None,
               p,table,norm)
    mode=r8.options["CP8_R8_FRONT"]
    if mode=="graph" and graph.graph is None:
        graph.compute()
        graph.capture()
    if mode=="graph":
        graph.graph.replay()
    else:
        graph.compute()
    r8.hits.append("front_"+mode)
    if local:
        r8.hits.append("front_local")
    if cp8_fusion.audit:
        r8.active=False
        try:
            ref=a(x)[0]
            # A single row is contiguous even when sliced. The reference norm
            # may update it in place, so keep the unnormalized QKV for audit.
            q,pair=layer._normalize_q_lora(ref[:,:1280].clone(memory_format=torch.contiguous_format))
            head=layer._compute_q_b(pair,p,None)
            comparisons=[(graph.split_kv,ref[:,1280:]),(graph.q,q),(graph.y,pair.q),
                         (graph.sy,pair.scale),(graph.head,head)]
            if local:
                comparisons.append((graph.merged,ref))
            if op is not None:
                comparisons.append((graph.index,op(q)[0]))
            for i,(raw,expected) in enumerate(comparisons):
                if not torch.equal(raw.view(torch.uint8),expected.view(torch.uint8)):
                    raise ValueError(("R8 front",len(x),i,raw.shape,expected.shape))
        finally:
            r8.active=True
    if op is not None:
        pair=Int8PerTokenInput(x=graph.q,q=graph.y,scale=graph.sy)
        operand.set((id(op),pair,graph.index))
    if r8.options.get("CP8_R8_PACK_SMALL")=="1":
        import cp8_r4
        cp8_r4.angular_input=(p,torch.view_as_real(table))
    return graph

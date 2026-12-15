"""Single native call for local WoA, requant and WoB. No persistent operand pointers."""
from contextlib import contextmanager
from contextvars import ContextVar
import torch
import cp8_r7
import cp8_r8 as r8
from cp8_r8_proj import eligible

current=ContextVar("r8_wo_b",default=None)


def install():
    import scnet_module_replay_entry as replay
    import cp8_r2
    if cp8_r2.joint_output is not None:
        return
    previous=replay.projection_mode

    @contextmanager
    def projection(layer):
        with previous(layer):
            if r8.active and layer.attn_tp_size==1:
                token=current.set(layer.wo_b)
                try:
                    yield
                finally:
                    current.reset(token)
            else:
                yield
    replay.projection_mode=projection
    cp8_r2.joint_output=project


def project(q,w,xs,s,z,replay):
    b=current.get()
    t=len(q)
    if (b is None or not eligible(b,8192,5120) or not 1<=t<=16 or z.dtype!=torch.bfloat16
            or q.shape!=(t,8,4096) or xs.numel()!=8*t or w.shape!=(8192,4096)
            or q.dtype!=torch.int8 or w.dtype!=torch.int8 or xs.dtype!=torch.float32
            or s.dtype!=torch.float32 or s.numel()!=8192
            or not all(v.is_contiguous() and v.device==q.device and v.data_ptr()%8==0
                       for v in (q,w,xs,s,z))):
        return None
    a=cp8_r7.empty("wo",(t,8192),q.device,torch.int8)
    sa=cp8_r7.empty("woscale",(t,1),q.device,torch.float32)
    out=z.new_empty((t,5120))
    rc=r8.library("joint","r8_output",10,1)(
        q.data_ptr(),w.data_ptr(),xs.data_ptr(),s.data_ptr(),b.weight.data_ptr(),
        b.weight_scale.data_ptr(),z.data_ptr(),a.data_ptr(),sa.data_ptr(),out.data_ptr(),
        t,torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(("joint output",rc))
    result=replay.FusedProjectionInput(a,sa,z.dtype)
    result._r8_owner=id(b)
    result._r8_out=out
    r8.hits.append("joint_oa")
    return result

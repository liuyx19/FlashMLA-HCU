"""Single-consumer FlashMLA to WoA handoff for CP8 replay."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path

import torch

enabled = False
audit = False
angular_input = None
prepared = None


def begin(first):
    global angular_input, audit
    require_consumed()
    angular_input = None
    audit = first


def require_consumed():
    if prepared is not None:
        raise RuntimeError("Missing WoA consumer for packed attention")


def vector_topk(native,scores,lengths,offsets,out):
    from r14_attention_m19_live import launcher
    rows,width = scores.shape
    samples = {(1024,262144):8192,(2048,131072):4096,
               (1920,130000):4096,(1908,130000):4096}.get((rows,width))
    if (not samples or scores.dtype!=torch.float32 or not scores.is_contiguous()
            or not scores.is_cuda or scores.data_ptr()%16 or out.shape!=(rows,512)
            or lengths.shape!=offsets.shape or lengths.shape!=(rows,)
            or not all(t.is_contiguous() and t.dtype==torch.int32 and t.device==scores.device
                       for t in (out,lengths,offsets)) or torch.cuda.is_current_stream_capturing()):
        return False
    fn = launcher(1024,samples)
    rc = fn(scores.data_ptr(),lengths.data_ptr(),offsets.data_ptr(),out.data_ptr(),None,
            rows,width,torch.cuda.current_stream(scores.device).cuda_stream)
    if rc:
        raise RuntimeError(('M19 TopK',rc))
    if audit:
        ref = torch.empty_like(out)
        native(scores,lengths,out_offsets=offsets,out_indices=ref)
        mismatch = int((out.sort(1).values!=ref.sort(1).values).sum())
        if mismatch:
            raise ValueError(('M19 TopK set',rows,width,mismatch))
    return True


def flash_to_woa(fn, spec, values):
    global prepared
    from r14_attention_m80_native import pack
    assert prepared is None
    csa = values['indices'].size(-1)==640
    order = torch.full_like(values['indices'],-1) if csa and audit else None
    ints, scales, mx, lse = packed(values,angular_input,order,csa)
    # Only the view and dtype of the returned tensor reach the WoA hook.
    # Use an identity-checked handle and avoid allocating BF16 storage.
    handle = values["q"]
    if audit:
        if csa:
            handle, maximum, normalizer = replay_csa(values,order)
        else:
            handle, maximum, normalizer = fn(spec,values)
        q, xs = torch.empty_like(ints), torch.empty_like(scales)
        pack(handle,q,xs,angular_input,4096,len(handle))
        diff = [int((a!=b).sum()) for a,b in
                ((q,ints),(xs,scales),(maximum,mx),(normalizer,lse))]
        if any(diff):
            raise ValueError(("FlashMLA to WoA mismatch",diff))
    prepared = (handle.data_ptr(),ints,scales)
    return handle,mx,lse


def take(x, angular):
    global prepared
    if prepared is None:
        return None
    ptr,ints,scales = prepared
    prepared = None
    if x.data_ptr()!=ptr or any(a.data_ptr()!=b.data_ptr() for a,b in zip(angular_input,angular)):
        raise RuntimeError("Unexpected WoA consumer or rotary inputs")
    return ints,scales


@lru_cache(None)
def library(kind='pack'):
    dll = ct.CDLL(str(Path(__file__).resolve().parents[2]/f"build/libcp8_{kind}.so"))
    symbol,n = {'pack':('cp8_flash_pack',11),'csa':('cp8_csa_pack',12),
                'replay':('flashmla_hcu_sparse_prefill',8)}[kind]
    call = getattr(dll,symbol)
    call.argtypes = [ct.c_void_p]*n + [ct.c_int]*3 + [ct.c_float,ct.c_size_t]
    call.restype = ct.c_int
    return call


def replay_csa(values,order):
    q,kv,ids = values['q'],values['kv'],values['indices']
    valid = (ids>=0) & (ids<len(kv))
    if values.get('topk_length') is not None:
        valid &= torch.arange(640,device=q.device) < values['topk_length'].view(-1,1,1)
    lens = valid.sum((1,2),dtype=torch.int32)
    if not torch.equal(order.sort(-1).values, torch.where(valid,ids,-1).sort(-1).values):
        raise ValueError('CSA index multiset changed')
    if not torch.equal(order>=0,torch.arange(640,device=q.device)<lens.view(-1,1,1)):
        raise ValueError('invalid CSA index prefix')
    out = torch.empty_like(q)
    mx = torch.empty(q.shape[:2],device=q.device,dtype=torch.float32)
    lse = torch.empty_like(mx)
    ts = [q,kv,order,values.get('attn_sink'),lens,out,mx,lse]
    rc = library('replay')(*[t.data_ptr() if t is not None else None for t in ts],
                           len(q),len(kv),640,values['sm_scale'],torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(('cp8_replay',rc))
    return out,mx,lse


def packed(values, angular, order=None, csa=False):
    q,kv,ids = values['q'],values['kv'],values['indices']
    pos,table = angular
    assert pos.dtype == torch.int64 and pos.shape == (len(q),) and pos.is_contiguous()
    assert table.is_contiguous() and table.shape[1:] == (32,2) and table.dtype==torch.float32
    out = torch.empty((len(q),8,4096),device=q.device,dtype=torch.int8)
    scales = torch.empty((len(q),8,1),device=q.device,dtype=torch.float32)
    mx = torch.empty((len(q),64),device=q.device,dtype=torch.float32)
    lse = torch.empty_like(mx)
    ts = [pos,table,scales,q,kv,ids,values.get('attn_sink'),values.get('topk_length'),out,mx,lse]
    if csa:
        ts.insert(0,order)
    rc = library('csa' if csa else 'pack')(*[t.data_ptr() if t is not None else None for t in ts],len(q),len(kv),
                   ids.shape[-1],values['sm_scale'],torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(('cp8_flash_pack',rc))
    return out,scales,mx,lse

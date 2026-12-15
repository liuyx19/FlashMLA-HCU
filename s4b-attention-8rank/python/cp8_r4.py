"""CP8 diagnostic hooks. Keep snapshots out of timed benchmark runs."""
import torch
import os
import ctypes as ct
from pathlib import Path
from functools import lru_cache

pending = None
mode = ""
tiles = 0
streams = {}
angular_input = None
prepared = None
pack_hits = 0
topk_hits = 0
screen_topk = os.getenv("CP8_SCREEN_TOPK")
seen = set()


def screen(native,scores,lengths,offsets,out):
    from cp8_r2 import measure
    from r14_attention_m13_live import launch_for
    from r14_attention_m19_live import launcher
    rows,width = scores.shape
    if (rows,width) in seen or width<8192 or width%4 or not scores.is_contiguous():
        return
    seen.add((rows,width))
    assert scores.dtype==torch.float32 and out.shape==(rows,512)
    assert all(a.is_contiguous() and a.dtype==torch.int32 for a in (out,lengths,offsets))
    ref = torch.empty_like(out)
    def base():
        native(scores,lengths,out_offsets=offsets,out_indices=ref)
    duration = measure(base)
    expected = ref.sort(1).values
    for threads,samples in ((512,2048),(1024,2048),(1024,4096),(1024,8192)):
        fn = launch_for(threads) if samples==2048 else launcher(threads,samples)
        stream = torch.cuda.current_stream().cuda_stream
        args = (scores.data_ptr(),lengths.data_ptr(),offsets.data_ptr(),out.data_ptr(),
                None,rows,width,stream)
        if fn(*args):
            continue
        ms = measure(lambda:fn(*args))
        mismatch = int((expected!=out.sort(1).values).sum())
        print(f"R4TOP {(torch.distributed.get_rank(),rows,width,threads,samples,mismatch,duration,ms)}",flush=True)


def begin(label, case):
    global mode, tiles, angular_input, pack_hits, topk_hits
    assert prepared is None
    mode, tiles, pack_hits = label, 0, 0
    topk_hits = 0
    angular_input = None
    return label in ("r4pack","r4") and case.endswith("/layer0")


def vector_topk(native,scores,lengths,offsets,out):
    global topk_hits
    import cp8_fusion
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
    if cp8_fusion.audit:
        ref = torch.empty_like(out)
        native(scores,lengths,out_offsets=offsets,out_indices=ref)
        mismatch = int((out.sort(1).values!=ref.sort(1).values).sum())
        if mismatch:
            raise ValueError(('M19 TopK set',rows,width,mismatch))
    topk_hits += 1
    return True


def flash_to_woa(fn, spec, values, audit):
    global prepared, pack_hits
    from r14_attention_m80_native import pack
    assert prepared is None
    csa = values['indices'].size(-1)==640
    import cp8_r7
    offset=cp8_r7.options.get("CP8_R7_STRESS_OFFSET")
    if not csa and cp8_r7.enabled and offset:
        if cp8_r7.options.get("CP8_R7_STRESS_ALL")!="1":
            raise ValueError("SWA offset injection requires stress checks")
        values=values.copy()
        for key,shift in zip(("indices","topk_length"),map(int,offset.split(","))):
            x=values[key]
            assert x.element_size()==4 and 0<=shift<64
            view=x.new_empty(x.numel()+shift)[shift:].view_as(x)
            values[key]=view.copy_(x)
    elif not csa and cp8_r7.enabled and values["indices"].data_ptr()%16:
        # Keep the captured tensors intact if a caller supplies a sliced view.
        values={**values,"indices":values["indices"].clone(memory_format=torch.contiguous_format)}
    if not csa and os.getenv("CP8_R7_STRESS_ALL")=="1":
        audit=True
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
        checks=int(os.getenv("CP8_R7_STRESS","0"))
        if not csa and checks:
            for run in range(checks):
                bf,mm,ll=fn(spec,values)
                ref_i,ref_s=torch.empty_like(q),torch.empty_like(xs)
                pack(bf,ref_i,ref_s,angular_input,4096,len(bf))
                again_i,again_s,again_m,again_l=packed(values,angular_input)
                mismatch=[int((a!=b).sum()) for a,b in (
                    (bf,handle),(q,ref_i),(xs,ref_s),(ints,again_i),(scales,again_s),
                    (again_i,ref_i),(again_s,ref_s),(again_m,mm),(again_l,ll))]
                if any(diff) or any(mismatch):
                    bad=(again_i!=ref_i).reshape(len(q),8,4096).sum(2)
                    initial=(q!=ints).reshape(len(q),8,4096).sum(2)
                    from cp8_r7 import enabled
                    print("R7_STRESS_DIFF",torch.distributed.get_rank(),enabled,len(q),
                          initial.nonzero()[:20].tolist(),diff,mismatch,
                          [(k,v.data_ptr()%256) for k,v in values.items() if isinstance(v,torch.Tensor)],
                          flush=True)
                    raise ValueError(("R7 SWA repeat",run,diff,mismatch,
                                      bad.nonzero()[:12].tolist(),(xs!=scales).nonzero()[:12].tolist()))
            print(f"R7_STRESS {torch.distributed.get_rank()} {len(q)} {checks}",flush=True)
        if any(diff):
            raise ValueError(("FlashMLA to WoA mismatch",diff))
        if csa and os.getenv("CP8_R8_TRACE")=="repeat":
            import cp8_r8_repeat
            cp8_r8_repeat.check(values,angular_input,order,(ints,scales,mx,lse))
    prepared = (handle.data_ptr(),ints,scales)
    pack_hits += 1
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


class ScorePipe:
    """Main stream produces logits. A side stream reads alternate buffers."""
    def __init__(self, scratch):
        self.main = torch.cuda.current_stream()
        if scratch.device not in streams:
            streams[scratch.device] = torch.cuda.Stream(device=scratch.device)
        self.side = streams[scratch.device]
        self.slots = [scratch,torch.empty_like(scratch)]
        self.done = [torch.cuda.Event(),torch.cuda.Event()]
        self.index = 0

    def next(self):
        if self.index >= 2:
            self.main.wait_event(self.done[self.index%2])
        return self.slots[self.index%2]

    def consume(self, logits):
        if logits.data_ptr() != self.slots[self.index%2].data_ptr():
            raise RuntimeError("indexer did not use its assigned buffer")
        self.side.wait_stream(self.main)
        return torch.cuda.stream(self.side)

    def finish(self, last):
        global tiles
        self.done[self.index%2].record(self.side)
        self.index += 1
        tiles += 1
        if last:
            self.main.wait_stream(self.side)


def check_index(fn, scores, lengths, offsets, selected, masked):
    import cp8_fusion
    if cp8_fusion.audit:
        ref = torch.empty_like(selected)
        fn(scores,lengths,offsets,ref,masked)
        if not torch.equal(selected,ref):
            delta = int((selected.sort(1).values != ref.sort(1).values).sum())
            print("TopK order / set", int((selected!=ref).sum()),delta,flush=True)
            if delta:
                raise ValueError(("TopK mismatch",delta))


@lru_cache(None)
def library(kind='pack'):
    path=Path(__file__).resolve().parents[2]/f"build/libcp8_{kind}.so"
    if kind in ("split","split_csa","split_replay"):
        import hashlib
        import cp8_r7
        path=cp8_r7.build/f"libr7_{kind}.so"
        cp8_r7.hashes[kind]=hashlib.sha256(path.read_bytes()).hexdigest()
        kind="pack" if kind=="split" else kind[6:]
    dll = ct.CDLL(str(path))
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
    import cp8_r7
    kind="split_replay" if cp8_r7.enabled and cp8_r7.options.get("CP8_R7_SPLIT_CSA")=="1" else "replay"
    rc = library(kind)(*[t.data_ptr() if t is not None else None for t in ts],
                           len(q),len(kv),640,values['sm_scale'],torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(('cp8_replay',rc))
    return out,mx,lse


def packed(values, angular, order=None, csa=False):
    q,kv,ids = values['q'],values['kv'],values['indices']
    pos,table = angular
    assert pos.dtype == torch.int64 and pos.shape == (len(q),) and pos.is_contiguous()
    assert table.is_contiguous() and table.shape[1:] == (32,2) and table.dtype==torch.float32
    import cp8_r7
    out = cp8_r7.empty("pack",(len(q),8,4096),q.device,torch.int8)
    scales = cp8_r7.empty("packscale",(len(q),8,1),q.device,torch.float32)
    mx = cp8_r7.empty("maximum",q.shape[:2],q.device,torch.float32)
    lse = cp8_r7.empty("lse",q.shape[:2],q.device,torch.float32)
    ts = [pos,table,scales,q,kv,ids,values.get('attn_sink'),values.get('topk_length'),out,mx,lse]
    if csa:
        ts.insert(0,order)
    kind='csa' if csa else 'pack'
    if not csa and cp8_r7.enabled and cp8_r7.options.get("CP8_R7_SPLIT_LDS")=="1":
        kind="split"
        cp8_r7.hits.append("split_lds")
    if csa and cp8_r7.enabled and cp8_r7.options.get("CP8_R7_SPLIT_CSA")=="1":
        kind="split_csa"
        cp8_r7.hits.append("split_csa")
    run = library(kind)
    if kind=="split_csa" and ids.shape[-1]==640:
        import cp8_r8
        if cp8_r8.active and cp8_r8.options.get("CP8_R8_STABLE")=="1":
            run = stable_csa()
            cp8_r8.hits.append("stable_csa")
    rc = run(*[t.data_ptr() if t is not None else None for t in ts],len(q),len(kv),
                   ids.shape[-1],values['sm_scale'],torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(('cp8_flash_pack',rc))
    return out,scales,mx,lse


@lru_cache(None)
def stable_csa():
    import cp8_r7,cp8_r8,hashlib
    path=cp8_r7.build/"libr8_stable_csa.so"
    cp8_r8.hashes["stable_csa"]=hashlib.sha256(path.read_bytes()).hexdigest()
    fn=ct.CDLL(str(path)).cp8_csa_pack
    fn.argtypes=library("split_csa").argtypes
    fn.restype=ct.c_int
    return fn


def check_packed(x, angular):
    global pending
    if pending is None:
        return
    from r14_attention_m80_native import pack
    from cp8_r2 import measure
    fn,spec,values,original = pending
    pending = None
    t = len(x)
    def normal():
        z,mx,lse = fn(spec,values)
        q = torch.empty((t,8,4096),device=x.device,dtype=torch.int8)
        scales = torch.empty((t,8,1),device=x.device,dtype=torch.float32)
        pack(z,q,scales,angular,4096,t)
        return q,scales,mx,lse
    def candidate():
        return packed(values,angular)
    ref,repeat,out = normal(),normal(),candidate()
    if torch.distributed.get_rank()==0 and values['indices'].shape[-1]==128:
        ix = torch.where(ref[0].flatten()!=out[0].flatten())[0]
        print('R4ERR',len(ix),int((ix%512>=448).sum()),ref[0].flatten()[ix[:18]].tolist(),
              out[0].flatten()[ix[:18]].tolist(),flush=True)
    def diffs(other):
        return [int((a!=b).sum()) for a,b in zip(ref,other)]
    row = (t,values['indices'].shape[-1],diffs(repeat),diffs(out),
           int((x.view_as(original[0])!=original[0]).sum()),
           float((ref[1]-out[1]).abs().max()),measure(normal),measure(candidate))
    print(f'R4PACK {torch.distributed.get_rank()} {row}',flush=True)


class Tail:
    def __init__(self):
        self.first = {}
        self.data = {}

    def capture(self, name, value):
        if value is None:
            return
        if name not in self.first:
            self.first[name] = value.detach().clone()
        mismatch = (value != self.first[name]).reshape(len(value), -1)
        self.data[name] = mismatch.sum(1).tolist()

    def check(self, values, out):
        q, kv = values['q'], values['kv'].view(-1,512)
        ids = values['indices'].view(len(q),-1)
        lens = values.get('topk_length')
        valid = (ids>=0) & (ids<len(kv))
        if lens is not None:
            valid &= torch.arange(ids.size(1),device=ids.device)[None,:] < lens.view(-1,1)
        slots = torch.where(valid,ids,-1)
        self.data = {'lengths':valid.sum(1).tolist()}
        self.capture('query',q)
        self.capture('ids',slots)
        rows = kv[slots.clamp_min(0).long()]
        self.capture('kv',torch.where(valid[:,:,None],rows,0))
        self.capture('attention',out[0])
        self.capture('lse',out[2])

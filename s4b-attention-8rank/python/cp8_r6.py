"""Compare backends on the actual local W8A8 operands."""
import ctypes
import os
from pathlib import Path
import torch
from cp8_r2 import measure

seen = set()
launch = None
enabled = False
final = False
tuned = os.getenv("CP8_R6_TUNED") == "1"
hits = []
screening = os.getenv("CP8_R6_SCREEN")
cache = {}


def fast(kernel, grid, args, n_ptrs, **kwargs):
    """Cache only the compiled specialization. Pointers and stream remain dynamic."""
    import triton
    device = args[0].device
    key = (kernel,device,grid,args[n_ptrs:],tuple(kwargs.items()),
           tuple((x.dtype,x.data_ptr()%16) for x in args[:n_ptrs]))
    compiled = cache.get(key)
    if compiled is None:
        cache[key] = kernel[grid](*args,**kwargs)
        return
    stream = torch.cuda.current_stream(device).cuda_stream
    hooks = triton.knobs.runtime
    if hooks.launch_enter_hook or hooks.launch_exit_hook:
        kernel[grid](*args,**kwargs)
        return
    compiled.run(*(grid+(1,)*(3-len(grid))),stream,compiled.function,
                 compiled.packed_metadata,None,None,None,*args)


def small(a, w, sx, sw, waves, order, groups=1):
    global launch
    if launch is None:
        lib = Path(__file__).resolve().parents[2]/"build/libr6_small.so"
        launch = ctypes.CDLL(str(lib)).r6_small
        launch.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int]*6 + [ctypes.c_void_p]
        launch.restype = ctypes.c_int
    m, n, k = len(a), len(w), a.shape[-1]
    assert a.is_contiguous() and w.is_contiguous() and sx.is_contiguous() and sw.is_contiguous()
    assert sx.dtype == sw.dtype == torch.float32 and a.dtype == w.dtype == torch.int8
    assert a.numel()==m*groups*k and w.shape==(n,k) and sx.numel()==m*groups and sw.numel()==n
    z = torch.empty((m,n),device=a.device,dtype=torch.bfloat16)
    err = launch(a.data_ptr(),w.data_ptr(),sx.data_ptr(),sw.data_ptr(),z.data_ptr(),
                 m,n,k,waves,order,groups,torch.cuda.current_stream(a.device).cuda_stream)
    if err:
        raise RuntimeError(("r6_small", err))
    return z


def add_hip(choices, a, w, sx, sw, groups=1):
    if len(a) <= 16:
        for waves in (1,2,4,8):
            for order in (0,1):
                choices[f'h{waves}s{order}'] = lambda j=waves,i=order: small(a,w,sx,sw,j,i,groups)


def screen(t, name, functions):
    if (t, name) in seen:
        return
    seen.add((t, name))
    rank = torch.distributed.get_rank()
    import cp8_fusion
    saved = cp8_fusion.audit
    cp8_fusion.audit = False
    try:
        _measure(t, name, functions, rank)
    finally:
        cp8_fusion.audit = saved


def _measure(t, name, functions, rank):
    ref = functions['r5']()
    for key, fn in functions.items():
        try:
            result = fn()
            assert result.shape == ref.shape and result.dtype == ref.dtype
            diff = int((result.view(torch.int16) != ref.view(torch.int16)).sum())
            ms = measure(fn)
            print(f"R6MM {rank} {t} {name} {key} {diff} {ms}", flush=True)
        except Exception as exc:
            print("R6ERR", rank, t, name, key, repr(exc)[:240], flush=True)


def install():
    from sglang.srt.layers.quantization.compressed_tensors import quant_ops as ops
    from lightop import gemm_ops
    import cp8_tune
    previous = ops.triton_scaled_mm

    def mm(a,b,scale_a,scale_b,out_dtype,bias=None,best_config=None):
        if not enabled and not screening:
            return previous(a,b,scale_a,scale_b,out_dtype,bias,best_config)
        def parent():
            return previous(a,b,scale_a,scale_b,out_dtype,bias,best_config)
        t,k = a.shape
        n = b.shape[1]
        name = {(5120,1792):'qa', (8192,5120):'ob', (1280,32768):'qb'}.get((k,n))
        if (not name or (t,name) in seen or a.dtype != torch.int8 or b.dtype != torch.int8
                or out_dtype != torch.bfloat16 or b.stride() != (1,k) or bias is not None):
            return parent()
        if not (a.is_contiguous() and scale_a.is_contiguous() and scale_b.is_contiguous()
                and scale_a.numel()==t and scale_b.numel()==n):
            return parent()
        if enabled:
            import cp8_fusion
            if (tuned or final) and 1 <= t <= 16 and name == 'qa':
                result = small(a,b.t(),scale_a,scale_b,4,1)
                backend = "hip4"
            elif 1 <= t <= 16 and name in ('qa','qb'):
                result = torch.empty((t,n),device=a.device,dtype=out_dtype)
                args = (a,b,scale_a,scale_b,result,t,n,k,32,128,64,0,1)
                fast(cp8_tune.linear,(n//128,),args,5,num_warps=4,num_stages=2)
                backend = "cached"
            elif not final and t >= 2048 and name in ('qa','ob'):
                result = ops.blaslt_scaled_mm(a,b.t(),scale_a,scale_b,out_dtype,None)
                backend = "lt"
            else:
                return parent()
            if cp8_fusion.audit:
                ref = parent()
                if not torch.equal(result.view(torch.int16),ref.view(torch.int16)):
                    raise ValueError(("R6",name,t,int((result!=ref).sum())))
            hits.append(name+"_"+backend)
            return result
        choices = dict(r5=parent,
            light=lambda:gemm_ops.triton_scaled_mm(a,b,scale_a,scale_b,out_dtype,None,None),
            lt=lambda:ops.blaslt_scaled_mm(a,b.t(),scale_a,scale_b,out_dtype,None))
        for idx in ([12,15] if t <= 16 else [0,1,5,7,9]):
            choices[f'tr{idx}'] = lambda idx=idx:cp8_tune.run(a,b,scale_a,scale_b,idx)
        add_hip(choices,a,b.t(),scale_a,scale_b)
        screen(t,name,choices)
        return parent()
    ops.triton_scaled_mm = mm

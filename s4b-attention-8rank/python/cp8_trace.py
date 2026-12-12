"""Diagnostic trace only. Never use these iterations for performance claims."""
import json
import sys
import torch


def trace(run, state, out, case, rank):
    calls = []
    active = {}
    def profile(frame, event, arg):
        code = frame.f_code
        path = code.co_filename
        if event == 'call' and ('/vendor/sglang/' in path or '/overlay/' in path or '/plugins/' in path):
            if code.co_name.startswith('<') or len(calls) >= 2500:
                return
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            shapes = {k: [list(v.shape), str(v.dtype), list(v.stride())]
                      for k, v in frame.f_locals.items() if isinstance(v, torch.Tensor)}
            active[frame] = b
            calls.append((path.split('/')[-1], code.co_name, shapes, a, b))
            a.record()
        elif event == 'return' and frame in active:
            active.pop(frame).record()
    sys.setprofile(profile)
    try:
        result = run(state)
    finally:
        sys.setprofile(None)
    torch.cuda.synchronize()
    if rank == 0:
        rows = [[file, name, shapes, a.elapsed_time(b)] for file,name,shapes,a,b in calls]
        (out/(case.replace('/', '-')+'.trace')).write_text(json.dumps(rows))
    return result

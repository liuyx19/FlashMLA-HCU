"""CP8 second round. Compare identical activation tensors before accepting a path."""
import os
import statistics
import torch
import triton
import cp8_fusion as r1

screen = os.getenv("CP8_R2_SCREEN", "")
seen = set()
tiles = {
    "wide": (64,256,64,4,2),
    "deep": (64,128,128,4,2),
    "narrow": (64,128,64,4,2),
    "small": (32,128,64,4,2),
    "single": (64,256,64,4,1),
    "eight": (128,256,64,8,2),
    "pre": (64,128,64,4,3),
    "m16": (16,128,64,4,2),
    "m16k": (16,128,128,4,2),
    "m16w": (16,256,64,4,2),
    "m32k": (32,128,128,4,2),
    "m16s": (16,64,64,2,2),
    "m16x": (16,64,128,2,2),
    "m32x": (32,64,128,2,2),
    "n128": (128,128,64,4,2),
    "m256": (256,128,64,8,2),
    "wide1": (128,256,64,8,1),
    "m128k": (128,128,128,8,2),
}


def enabled(t):
    if r1.round3():
        return 1 <= t <= 16 or 512 <= t <= 4096
    if os.getenv("CP8_SMALL_SCREEN"):
        return 1 <= t <= 16
    return 512 <= t <= 4096 and (bool(screen) or r1.variant in ("r2", "r2paired"))


def measure(run):
    run()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(14)]
    events[0].record()
    for event in events[1:]:
        run()
        event.record()
    events[-1].synchronize()
    return round(statistics.median(a.elapsed_time(b) for a,b in zip(events,events[1:])),6)


joint_output = None
large_fast = None


def output(x, weight, angular, bucket, padded, replay):
    from r14_attention_m80_native import pack
    from sglang.kernels.ops.attention.dsv4 import fused_rope_inplace
    from sglang.kernels.ops.gemm import dsv41_int8 as native
    from lightop.quant import per_token_quant_int8
    t = len(x)
    import cp8_r4
    prepared = cp8_r4.take(x, angular)
    if os.getenv("CP8_PACK_CHECK"):
        cp8_r4.check_packed(x,angular)
    pos, table = angular
    w, s = weight.weight, weight.weight_scale
    assert replay._ff1 and replay.enabled("FF1") and w.is_contiguous() and s.is_contiguous()
    assert w.shape == (8192,4096) and s.shape == (8192,1) and table.is_contiguous()

    def reference():
        if bucket:
            return padded()(x, w, s, 8, 1024, angular=angular, bucket=triton.cdiv(t,512)*512)[:t]
        a = x.clone().view(t,64,512)
        fused_rope_inplace(a[..., -64:], None, torch.view_as_complex(table), positions=pos, inverse=True)
        a = a.view(t,8,4096)
        if t < 1024:
            z = native._project_unpacked(a, w, s, 8, 1024)
            return replay.FusedProjectionInput(*per_token_quant_int8(z.flatten(1)), x.dtype)
        return r1.project(a,w,s,native.load_native(),native.quantize,replay,0,reference=True)

    def run(name):
        import cp8_r7
        bm,bn,bk,waves,stages = tiles[name]
        if prepared is None:
            q = cp8_r7.empty("pack",(t,8,4096),x.device,torch.int8)
            xs = cp8_r7.empty("packscale",(t,8,1),x.device,torch.float32)
            pack(x,q,xs,angular,4096,t)
        else:
            q,xs = prepared
        z = cp8_r7.empty("group",(t,8192),x.device,x.dtype)
        if joint_output is not None and t<=16:
            result=joint_output(q,w,xs,s,z,replay)
            if result is not None:
                return result
        import cp8_r6
        active = cp8_r6.enabled and (not cp8_r6.final or t <= 16 or 512 <= t <= 1025)
        if cp8_r6.enabled and t>1025 and large_fast and large_fast("oa"):
            active=True
        tuned = active and (cp8_r6.tuned or cp8_r6.final) and 512 <= t <= 1025
        if tuned:
            bm,bn,bk,waves,stages = tiles["eight" if t < 1024 else "m128k"]
        grid = (triton.cdiv(t,bm)*(1024//bn),8)
        args = (q,w,z,xs,s,t,bm,bn,bk,True)
        if cp8_r7.enabled and t >= 2048 and cp8_r7.projection(
                "oa",(q,w,xs,s,z,None,None),
                lambda:r1.grouped_mm[grid](*args,num_warps=waves,num_stages=stages)):
            pass
        elif active:
            cp8_r6.fast(r1.grouped_mm,grid,args,5,num_warps=waves,num_stages=stages)
            cp8_r6.hits.append("grouped_tuned" if tuned else "grouped")
        else:
            r1.grouped_mm[grid](*args,num_warps=waves,num_stages=stages)
        if os.getenv("CP8_R6_TILES") and t >= 512:
            import cp8_r6_tiles
            cp8_r6_tiles.grouped(q,w,xs,s,t,z)
        if os.getenv("CP8_R6_SCREEN") and t <= 16:
            def parent():
                buf = torch.empty_like(z)
                r1.grouped_mm[(triton.cdiv(t,bm)*(1024//bn),8)](
                    q,w,buf,xs,s,t,bm,bn,bk,True,num_warps=waves,num_stages=stages)
                return buf
            choices = dict(r5=parent)
            def cached():
                buf = torch.empty_like(z)
                cp8_r6.fast(r1.grouped_mm,grid,(q,w,buf,xs,s,t,bm,bn,bk,True),5,
                            num_warps=waves,num_stages=stages)
                return buf
            cached()
            choices['cached'] = cached
            cp8_r6.add_hip(choices,q,w,xs,s,8)
            cp8_r6.screen(t,"oa",choices)
        if t < 1024:
            return replay.FusedProjectionInput(*per_token_quant_int8(z), x.dtype)
        y = cp8_r7.empty("wo",(t,8192),x.device,torch.int8)
        scale = cp8_r7.empty("woscale",(t,1),x.device,torch.float32)
        if active:
            cp8_r6.fast(r1.requant_bf16,(t,),(z,y,scale),3,num_warps=8,num_stages=1,enable_fp_fusion=False)
            cp8_r6.hits.append("requant")
        else:
            r1.requant_bf16[(t,)](z,y,scale,num_warps=8,num_stages=1,enable_fp_fusion=False)
        return replay.FusedProjectionInput(y,scale,x.dtype)

    if screen:
        ref = reference()
        if t not in seen:
            seen.add(t)
            for name in screen.split(','):
                try:
                    result = run(name)
                    diff = [int((a!=b).sum()) for a,b in ((result.quantized,ref.quantized),(result.scales,ref.scales))]
                    ms = measure(lambda:run(name))
                    print(f"R2OUT {torch.distributed.get_rank()} {t} {int(bucket)} {name} {diff} {ms}",flush=True)
                except Exception as e:
                    print(f"R2ERR {t} {name} {str(e)[-250:]}",flush=True)
        return ref
    if r1.variant in ("r3safe", "r3final") and t >= 2048:
        result = run("m128k")
    else:
        result = run("m16k" if t <= 16 else "deep" if t < 1024 else "eight")
    if r1.audit:
        ref = reference()
        if not torch.equal(ref.quantized, result.quantized) or not torch.equal(ref.scales, result.scales):
            raise ValueError(("round2 WoB input", t, bucket))
    r1.hits += 1
    return result

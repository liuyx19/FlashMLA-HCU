"""CP8 WoA experiments. Only entered from the BF16 / FF1 grouped projection."""
import os
import statistics
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

variant = os.getenv("CP8_VARIANT", "baseline")
screen = os.getenv("CP8_SCREEN", "")
audit = False
hits = 0
small_hits = 0
overlap_hits = 0


def round3():
    return variant in ("r3", "r3cp", "r3q", "r3safe", "r3final")
seen = set()


def active():
    return variant not in ("baseline", "control") or bool(screen)


@triton.jit
def pack(X, Q, S, T, MAJOR: tl.constexpr):
    r = tl.program_id(0)
    j = tl.arange(0, 4096)
    v = tl.load(X + r * 4096 + j).to(tl.float32)
    a = tl.maximum(tl.max(tl.abs(v), 0), 1.0e-10)
    tl.store(S + r, a / 127.0)
    dst = (r % 8) * T + r // 8 if MAJOR else r
    tl.store(Q + dst * 4096 + j, libdevice.round(v * (127.0 / a)).to(tl.int8))


@triton.jit
def grouped_mm(Q, W, C, XS, WS, T, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
               FUSE: tl.constexpr):
    g = tl.program_id(1)
    pid = tl.program_id(0)
    m = pid // (1024 // BN) * BM + tl.arange(0, BM)
    n = pid % (1024 // BN) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.int32)
    for i in range(4096 // BK):
        a = tl.load(Q + ((m[:, None] % T) * 8 + g) * 4096 + i * BK + k[None, :])
        b = tl.load(W + (g * 1024 + n[None, :]) * 4096 + i * BK + k[:, None])
        acc = tl.dot(a, b, acc, out_dtype=tl.int32)
    ptr = C + (m[:, None] * 8 + g) * 1024 + n[None, :]
    if FUSE:
        sx = tl.load(XS + m * 8 + g, m < T, 0.)
        sw = tl.load(WS + g * 1024 + n)
        z = (acc.to(tl.float32) * sx[:, None]) * sw[None, :]
        tl.store(ptr, z.to(tl.bfloat16), m[:, None] < T)
    else:
        tl.store(ptr, acc, m[:, None] < T)


@triton.jit
def requant_bf16(X, Q, S):
    row = tl.program_id(0)
    off = row * 8192 + tl.arange(0, 8192)
    v = tl.load(X + off).to(tl.float32)
    a = tl.maximum(tl.max(tl.abs(v)), 1e-10)
    tl.store(Q + off, libdevice.nearbyint(v * (127 / a)).to(tl.int8))
    tl.store(S + row, a / 127)


def project(x, w, s, ops, quantize, replay, algo, *, reference=False):
    global hits
    from scnet_module_replay_kernels import requant_wo_a
    t = x.shape[0]

    def run(name):
        major = name in ("group", "pack")
        if name == "pack":
            q = torch.empty((8, t, 4096), device=x.device, dtype=torch.int8)
            xs = torch.empty((t, 8, 1), device=x.device, dtype=torch.float32)
            pack[(t * 8,)](x, q, xs, t, True, num_warps=4)
        else:
            q, xs = quantize(x)
            if major:
                q = q.transpose(0, 1).contiguous()
        fuse = name in ("bf64", "bf128", "bfwide", "bfk")
        raw = torch.empty((*q.shape[:2], 1024), device=x.device,
                          dtype=torch.bfloat16 if fuse else torch.int32)
        if name in ("mm128", "mm64") or fuse:
            bm = 128 if name in ("mm128", "bf128") else 64
            bn = 256 if name == "bfwide" else 128
            bk = 128 if name == "bfk" else 64
            grouped_mm[(triton.cdiv(t, bm) * (1024//bn), 8)](
                q, w, raw, xs, s, t, bm, bn, bk, fuse, num_warps=4, num_stages=2)
        elif name in ("baseline", "pack", "group"):
            ops.gemm_out(q, w, raw, 8, 0, major, 0 if major else algo)
        else:
            raise ValueError(name)
        if fuse:
            y = torch.empty((t, 8192), device=x.device, dtype=torch.int8)
            scales = torch.empty((t, 1), device=x.device, dtype=torch.float32)
            requant_bf16[(t,)](raw, y, scales, num_warps=8, num_stages=1, enable_fp_fusion=False)
            fused = replay.FusedProjectionInput(y, scales, x.dtype)
        elif major:
            y = torch.empty((t, 8192), device=x.device, dtype=torch.int8)
            scales = torch.empty((t, 1), device=x.device, dtype=torch.float32)
            requant_wo_a[(t,)](raw, xs, s, y, scales, GROUP_ROWS=t,
                               num_warps=8, num_stages=1, enable_fp_fusion=False)
            fused = replay.FusedProjectionInput(y, scales, x.dtype)
        else:
            fused = replay.fused_projection(raw, xs, s, x.dtype)
        return fused, (q.transpose(0, 1) if major else q, xs,
                       raw.transpose(0, 1) if major else raw, fused.quantized, fused.scales)

    def expected(ref, values):
        if values[2].dtype == torch.bfloat16:
            scaled = ((ref[2].float() * ref[1]) * s.view(8, 1024)).bfloat16()
            return (*ref[:2], scaled, *ref[3:])
        return ref

    if screen and t not in seen:
        seen.add(t)
        ref = run("baseline")[1]
        for name in screen.split(","):
            try:
                check = run(name)[1]
                diffs = [int((a != b).sum()) for a, b in zip(check, expected(ref, check))]
                del check
                events = [torch.cuda.Event(enable_timing=True) for _ in range(15)]
                for ev in events:
                    run(name)
                    ev.record()
                torch.cuda.synchronize()
                ms = statistics.median(a.elapsed_time(b) for a, b in zip(events[2:], events[3:]))
                print(f"SCREEN {torch.distributed.get_rank()} {t} {name} {diffs} {ms}", flush=True)
            except Exception as e:
                print("SCREEN_ERROR", t, name, str(e)[-450:], flush=True)
        del ref
    if reference:
        return run("bfwide")[0]
    fused, values = run("bfwide" if variant in ("r2", "r2paired") or round3() else variant)
    if audit and variant != "baseline":
        ref = run("baseline")[1]
        for label, a, b in zip(("q", "xs", "raw", "WoB.q", "WoB.scale"), values, expected(ref, values)):
            if not torch.equal(a, b):
                raise ValueError((variant, label, t, int((a != b).sum())))
    hits += int(variant != "baseline")
    return fused

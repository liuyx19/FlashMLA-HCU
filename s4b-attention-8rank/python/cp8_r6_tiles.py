"""Isolated live tile scans, without changing the selected R6 implementations."""
import torch
import triton
import cp8_r6 as r6


def install():
    import cp8_query
    import cp8_fusion
    original = cp8_query.fused

    def query(a,b,sa,sb,positions,table,ops):
        t = len(a)
        if (t,'expand') not in r6.seen:
            def run(bm,bn,bk,waves,stages):
                buf = torch.empty((t,32768),device=a.device,dtype=torch.bfloat16)
                grid = (triton.cdiv(t,bm)*(32768//bn),)
                args = (a,b,sa,sb,buf,positions,torch.view_as_real(table),t,bm,bn,bk,True,2,2)
                r6.fast(cp8_query.expand,grid,args,7,num_warps=waves,num_stages=stages)
                return buf
            trials = [(256,128,64,8,2),(128,256,64,8,2),(128,128,64,4,2),
                      (128,128,128,8,2),(64,128,128,4,2),(128,128,64,4,3)]
            choices = dict(r5=lambda:original(a,b,sa,sb,positions,table,ops))
            for cfg in trials:
                choices['x'.join(map(str,cfg))] = lambda cfg=cfg:run(*cfg)
            r6.screen(t,'expand',choices)
        return original(a,b,sa,sb,positions,table,ops)
    cp8_query.fused = query


def grouped(q,w,xs,s,t,result):
    if (t,'group') in r6.seen:
        return
    import cp8_fusion
    def run(bm,bn,bk,waves,stages,cache=True):
        z = torch.empty_like(result)
        grid = (triton.cdiv(t,bm)*(1024//bn),8)
        args = (q,w,z,xs,s,t,bm,bn,bk,True)
        if cache:
            r6.fast(cp8_fusion.grouped_mm,grid,args,5,num_warps=waves,num_stages=stages)
        else:
            cp8_fusion.grouped_mm[grid](*args,num_warps=waves,num_stages=stages)
        return z
    trials = [(128,128,128,8,2),(128,256,64,8,2),(64,128,128,4,2),
              (128,128,64,4,2),(256,128,64,8,2),(64,256,64,4,3)]
    default = 0 if t>=2048 else 1 if t>=1024 else 2
    choices = dict(r5=lambda:run(*trials[default],cache=False))
    for cfg in trials:
        choices['x'.join(map(str,cfg))] = lambda cfg=cfg:run(*cfg)
    r6.screen(t,'group',choices)

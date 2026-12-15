"""Measure exact score and selection after validating each candidate."""
import statistics
import sys
import torch
import cp8_compact
from smoke import function, invoke
from test_compact import inputs, original


def check(m,n,split,order,variants):
    q,k,sf,w,start,end = inputs(m,n)
    x = q,k,sf,w,start,end
    ref = torch.empty((m,n),device="cuda")
    invoke(original,[*x,ref],[m,n,n,split,order])
    m19 = function(f"../replay-bundle/repo/runtime/overlay-p/m19_topk_1024_{8192 if n==262144 else 4096}.so",
                   "m8_launch",5,2)
    gold=torch.empty((m,512),device="cuda",dtype=torch.int32)
    invoke(m19,[ref,end,start,gold,None],[m,n])
    select = function("build/libr7_select.so","r7_track",5,2)
    runs={}
    for v in ["base"]+variants:
        lib = "7_rotcompact" if v=="base" else "8_"+v
        compact = function(f"build/libr{lib}.so","r7_compact",12,6)
        def run(audit=False,marks=None,fn=compact,name=v):
            def filter_scores(qp,kp,sp,wp,*args):
                wt = w.view(-1,32,32).transpose(1,2).contiguous() if name.endswith("_w") else w
                if name.startswith("pair2"):
                    wt=w.view(-1,2,16,32).permute(0,3,2,1).contiguous()
                if name=="wcomb_w":
                    wt=w.view(-1,32,16,2).transpose(1,2).contiguous()
                if name.startswith("wg"):
                    size=int(name[2])
                    if name[3]=="d":
                        wt=w.view(-1,32,8,4).transpose(1,2).contiguous()
                    else:
                        wt=w.view(-1,32,32//size,2,size//2).permute(0,2,3,1,4).contiguous()
                qt = (q.view(-1,2,16,32,4,4,8).permute(0,3,4,1,5,2,6).contiguous()
                      if name=="wave_w" else q)
                return fn(qt.data_ptr(),kp,sp,wt.data_ptr(),*args)
            return cp8_compact.select(q,k,sf,w,start,end,original,filter_scores,split,order,
                    16384,n//8,diagnostic=audit,marks=marks,selector=select,repair=m19)
        out,status,cnt,val,ids,limit=run(True)
        assert status==0, (v,status,cnt.max())
        valid = torch.arange(n//8,device=q.device)[None,:]<cnt[:,None]
        got = ref.gather(1,ids.masked_fill(~valid,0).long())
        assert torch.equal(val[valid].view(torch.int32),got[valid].view(torch.int32)), v
        assert torch.equal(cnt.long(),(ref>=limit[:,None]).sum(1)), v
        assert torch.equal(gold.sort(1).values,out.sort(1).values), v
        runs[v] = run
        print("VERIFIED",m,n,v,int(cnt.max()))
    times = {v:[] for v in runs}
    keys = list(runs)
    for i in range(17):
        for v in keys[i%len(keys):]+keys[:i%len(keys)]:
            ev=[torch.cuda.Event(enable_timing=True) for _ in range(5)]
            ev[0].record()
            out,status=runs[v](marks=ev[1:4])
            ev[-1].record()
            ev[-1].synchronize()
            assert status==0
            if i>=2:
                times[v].append([ev[0].elapsed_time(ev[-1])]+
                                [a.elapsed_time(b) for a,b in zip(ev,ev[1:])])
    for v in keys:
        print("SCREEN",m,n,v,*[round(statistics.median(span),6) for span in zip(*times[v])])


torch.manual_seed(831)
for shape in [(1024,262144,8,1),(2048,131072,8,0),(4096,65536,16,0)]:
    check(*shape,sys.argv[1:] or ["raw","now","late","noprio","raw_w"])

"""Synthetic comparison with original DG-THREE and vector TopK on gfx936."""
from pathlib import Path
import sys
import statistics
import os
import torch
from smoke import function, invoke

sys.path.insert(0,str(Path("s4b-attention-8rank/python").resolve()))
import cp8_compact

device="cuda"
original=function("../replay-bundle/repo/runtime/standalone/dg-three/score.so","dg_hist_score",7,5)
selector=function("build/libr7_select.so","r7_select",5,2) if os.getenv("R7_HIP_SELECT") else None
compact=function("build/libr7_"+os.getenv("R7_COMPACT","compact")+".so","r7_compact",12,6)


def inputs(m,n):
    q=torch.randn((m,32,128),device=device,dtype=torch.bfloat16)
    w=torch.rand((m,32),device=device)
    k=torch.randint(0,256,(n,64),dtype=torch.uint8,device=device)
    sf=torch.randint(118,129,(n,4),dtype=torch.uint8,device=device).view(torch.int32)
    start=torch.zeros(m,dtype=torch.int32,device=device)
    end=torch.full_like(start,n)-torch.arange(m,dtype=torch.int32,device=device)%64
    return q,k,sf,w,start,end


def measure(fn):
    fn()
    events=[torch.cuda.Event(enable_timing=True) for _ in range(10)]
    events[0].record()
    for e in events[1:]:
        fn()
        e.record()
    events[-1].synchronize()
    return round(statistics.median(a.elapsed_time(b) for a,b in zip(events,events[1:])),5)


def check(m,n,splits,mode,first,cap):
    tensors=inputs(m,n)
    ref=torch.empty((m,n),device=device)
    def dense():
        invoke(original,[*tensors,ref],[m,n,n,splits,mode])
    def run(diag=False):
        return cp8_compact.select(*tensors,original,compact,splits,mode,first,cap,diag,selector=selector)
    dense()
    out,status,cnt,values,ids,limit=run(True)
    print("COMPACT",m,n,first,cap,status,int(cnt.min()),int(cnt.max()))
    assert (cnt<=cap).all()
    # All candidates must match their original FP32 scores, irrespective of ties.
    valid=torch.arange(cap,device=device)[None,:]<cnt[:,None]
    v=ref.gather(1,ids.masked_fill(~valid,0).long())
    assert torch.equal(v[valid].view(torch.int32),values[valid].view(torch.int32))
    assert torch.equal((ref>=limit[:,None]).sum(1),cnt.long())
    gold=ref.topk(513,dim=1)
    tied=bool((gold.values[:,511]==gold.values[:,512]).any())
    assert (status==8 and tied) or (status==0 and not tied)
    if not tied:
        assert torch.equal(gold.indices[:,:512].sort(1).values,out.long().sort(1).values)
    else:
        assert torch.equal(gold.values,values.topk(513,dim=1).values)
    samples=8192 if n==262144 else 4096
    if n>=65536:
        m19=function(f"../replay-bundle/repo/runtime/overlay-p/m19_topk_1024_{samples}.so",
                     "m8_launch",5,2)
        chosen=torch.empty((m,512),dtype=torch.int32,device=device)
        def base():
            dense()
            invoke(m19,[ref,tensors[-1],tensors[-2],chosen,None],[m,n])
        base()
        if selector:
            tracked=function("build/libr7_select.so","r7_track",5,2)
            hits=[]
            def repaired():
                return cp8_compact.select(*tensors,original,compact,splits,mode,first,cap,
                                          selector=tracked,repair=m19,hits=hits)
            fixed,reason=repaired()
            assert not reason and torch.equal(chosen.sort(1).values,fixed.sort(1).values)
            assert bool(hits)==tied
            for rows in ([0],[7,13,m-1],list(range(32))):
                subset=torch.tensor(rows,device=device,dtype=torch.int32)
                fixed.fill_(-1)
                cp8_compact.repair_rows(tensors,subset,fixed,original,m19)
                assert torch.equal(chosen[rows].sort(1).values,fixed[rows].sort(1).values)
                assert (fixed[32]==-1).all()
            print("REPAIR_OK",m,n,hits[:1],measure(repaired))
        if out is not None:
            assert torch.equal(chosen.sort(1).values,out.sort(1).values)
        print("TIMING",m,n,measure(dense),measure(base),measure(run),status)
        timings=[]
        for _ in range(9):
            events=[torch.cuda.Event(enable_timing=True) for i in range(5)]
            events[0].record()
            cp8_compact.select(*tensors,original,compact,splits,mode,first,cap,marks=events[1:4],selector=selector)
            events[-1].record()
            events[-1].synchronize()
            timings.append([x.elapsed_time(y) for x,y in zip(events,events[1:])])
        print("STAGES",m,n,[round(statistics.median(column),5) for column in zip(*timings)])
        for name in os.getenv("CP8_R7_LIBS","linear,static,pair").split(","):
            fn=function(f"build/libr7_{name}.so","dg_hist_score",7,5)
            candidate=torch.empty_like(ref)
            def trial():
                invoke(fn,[*tensors,candidate],[m,n,n,splits,mode])
            trial()
            print("SCORE_MS",m,n,name,measure(trial),int((candidate.view(torch.int32)!=ref.view(torch.int32)).sum()))
            assert torch.equal(candidate.view(torch.int32),ref.view(torch.int32))
    else:
        assert not status
        assert cp8_compact.select(*tensors,original,compact,splits,mode,first,513,selector=selector)[1]&2
        assert cp8_compact.select(*tensors,original,compact,splits,mode,first,cap,
                                   selector=selector,lengths=tensors[-1]-1)[1]&32
        tensors[-2][1]=17
        assert run()[1]&4
        tensors[-2].zero_()
        tensors[-1][0]=first-1
        assert run()[1]&4
        tensors[-1].fill_(n)
        tensors[3].zero_()
        assert cp8_compact.select(*tensors,original,compact,splits,mode,first,n,selector=selector)[1]==8
        prefix=torch.zeros((m,first),device=device)
        prefix[:,1::2]=-0.
        status=torch.zeros(1,device=device,dtype=torch.int32)
        invoke(compact,[*tensors,prefix,limit,values,ids,cnt,status],
               [m,n,first,cap,splits,mode])
        assert not int(status) and (cnt==n).all()
        included=values.gather(1,ids.argsort(dim=1)[:,:first])
        assert torch.equal(included.view(torch.int32),prefix.view(torch.int32))
        print("SIGNED_ZERO_OK")
        tensors[3][0].fill_(float("nan"))
        assert run()[1]&1
        print("REJECTION_OK")


if __name__=="__main__":
    torch.manual_seed(4242)
    if selector is not None:
        ids=torch.arange(1024,device=device,dtype=torch.int32)
        for length in (511,512,513,1024,1025):
            x=ids.float()-511
            count=torch.tensor([length],device=device,dtype=torch.int32)
            out=torch.empty_like(ids[:512])
            status=torch.zeros_like(count)
            invoke(selector,[x,ids,count,out,status],[1,1024])
            if length<512 or length>1024:
                assert int(status)==16
            else:
                assert int(status)==0 and torch.equal(out.sort().values,ids[length-512:length])
        count.fill_(1024)
        for a,b in [(-0.,0.),(0.5,0.5)]:
            status.zero_()
            x[511],x[512]=a,b
            invoke(selector,[x,ids,count,out,status],[1,1024])
            assert int(status)==8
            queue=torch.zeros(3,device=device,dtype=torch.int32)
            tracked=function("build/libr7_select.so","r7_track",5,2)
            invoke(tracked,[x,ids,count,out,queue],[1,1024])
            assert queue.tolist()==[8,1,0]
    check(64,4096,2,1,1024,4096)
    shapes=[(1024,262144,8,1),(2048,131072,8,0),(4096,65536,16,0)]
    if os.getenv("R7_COMPACT")=="tails":
        shapes=[(1920,130000,8,0),(1908,130000,8,0)]
    for m,n,splits,mode in shapes:
        check(m,n,splits,mode,16384,n//8)

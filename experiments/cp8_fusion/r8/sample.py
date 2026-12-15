"""Use prefix data only for a proposed bound. Validate all accepted rows and repairs."""
import sys
import torch
import cp8_compact
from smoke import function,invoke
from test_compact import inputs,original,measure


def trial(m,n,split,order,kind="normal"):
    q,k,sf,w,ks,ke=inputs(m,n)
    if kind=="biased":
        sf[2048:].view(torch.uint8).fill_(102)
    if kind in ("ties","overflow"):
        w.zero_()
    ref=torch.empty((m,n),device=q.device)
    invoke(original,[q,k,sf,w,ks,ke,ref],[m,n,n,split,order])
    size=8192 if n==262144 else 4096
    m19=function(f"../replay-bundle/repo/runtime/overlay-p/m19_topk_1024_{size}.so","m8_launch",5,2)
    gold=torch.empty((m,512),device=q.device,dtype=torch.int32)
    invoke(m19,[ref,ke,ks,gold,None],[m,n])
    expected=gold.sort(1).values
    selector=function("build/libr8_resample.so","r7_track",5,2)
    options=[(16384,512),(8192,256),(4096,128),(4096,96),(4096,64),
             (2048,128),(2048,96),(2048,64),(2048,48),(2048,32),
             (1024,48),(1024,32)]
    if kind=="large":
        options=[(16384,512),(4096,96),(4096,64),(4096,48),(4096,32),(2048,48),(2048,32)]
    for first,rank in options if kind in ("normal","large") else [(2048,64)]:
        cap=n if kind=="ties" else n//8
        if kind=="large" and rank<512:
            cap=max(n//16,8192)
        tag="fast" if "emit" in sys.argv else "rank"
        lib=("fast512" if tag=="fast" else "guard_w") if rank==512 else tag+str(rank)
        if n%128 or m%32:
            lib+="_tails"
        fn=function("build/libr8_"+lib+".so","r8_checked",13,6)
        def pack(qp,kp,sp,wp,*args):
            tmp=torch.nn.functional.pad(w,(0,0,0,-len(w)%32)) if len(w)%32 else w
            wt=tmp.view(-1,32,32).transpose(1,2).contiguous()
            return fn(qp,kp,sp,wt.data_ptr(),ke.data_ptr(),*args)
        def run(audit=False,hits=None):
            return cp8_compact.select(q,k,sf,w,ks,ke,original,pack,split,order,first,cap,
                diagnostic=audit,selector=selector,repair=m19,hits=hits)
        hits=[]
        out,reason,count,values,ids,bound=run(True,hits)
        short=int((count<512).sum())
        if kind=="overflow":
            assert reason&2 and out is None
        if kind in ("biased","ties"):
            assert not reason and hits==["repair_32"],(kind,hits,reason)
            assert (short==32)==(kind=="biased")
        ms=0
        if not reason:
            assert torch.equal(expected,out.sort(1).values)
            for b in range(0,m,128):
                sl=slice(b,b+128)
                ok=torch.arange(cap,device=q.device)[None,:]<count[sl,None]
                got=ref[sl].gather(1,ids[sl].masked_fill(~ok,0).long())
                assert torch.equal(got[ok].view(torch.int32),values[sl][ok].view(torch.int32))
                assert torch.equal((ref[sl]>=bound[sl,None]).sum(1),count[sl].long())
            def call():
                idx,status=run()
                assert idx is not None and status==0
            ms=measure(call)
        print("SAMPLE",m,n,kind,first,rank,cap,int(count.min()),int(count.max()),short,
              int(hits[0][7:]) if hits else 0,reason,ms,flush=True)


if __name__=="__main__":
    torch.manual_seed(8701)
    if "tails" in sys.argv:
        for m,n in ((3962,65000),(3828,130000),(4096,65536)):
            trial(m,n,16,0,"large")
        sys.exit()
    if "large" in sys.argv:
        for n in (65536,131072,262144):
            trial(4096,n,16,0,"large")
        sys.exit()
    for test in ("biased","ties","overflow"):
        trial(32,65536,1,0,test)
    for dims in ((4096,65536,16,0),(2048,131072,8,0),(1024,262144,8,1)):
        trial(*dims)

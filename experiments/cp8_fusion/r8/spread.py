"""Exact screen after strided sampling with original-order M19 repairs."""
import sys
import torch
import cp8_compact
from smoke import function,invoke
from test_compact import inputs,original,measure

library=next((a[8:] for a in sys.argv if a.startswith("restore=")),"spread_twin")
assert library in ("spread","spread_twin","spread_bound")
spread=function(f"build/libr8_{library}.so","r8_spread",4,2)
restore=function(f"build/libr8_{library}.so","r8_restore",4,2)
select=function("build/libr8_resample.so","r7_track",5,2)
replay="replay" in sys.argv
grid="grid" in sys.argv
chunk="chunk" in sys.argv
part_kind="body" if "body" in sys.argv else "part"
tight="tight" in sys.argv
split_test="splits" in sys.argv
variants=next((a[5:].split(",") for a in sys.argv if a.startswith("test=")),[])
plans=[(16,16,-1),(8,16,-1),(32,16,-1),(64,16,-1)]
plans.extend((16,ns,seq) for ns in (2,4,8,12,16,24,32,64) for seq in (0,1))
if replay:
    select=function("build/libr8_mark.so","r7_track",5,2)
    scatter=function("build/libr8_replay_tie.so","r8_tie",5,4)


def check(m,n,kind):
    q,k,sf,w,ks,ke=inputs(m,n)
    stride=(n-16384)//4096
    span=stride<<12
    split=min(16,m//32)
    if kind=="ties":
        w.zero_()
    elif kind=="under":
        sf[1:span].view(torch.uint8).fill_(103)
        sf[0:span:stride].view(torch.uint8).fill_(126)
        sf[span:].view(torch.uint8).fill_(103)
    elif kind=="invalid":
        ke[0]=span-1
    k2,s2=map(torch.empty_like,(k,sf))
    m19=function(f"../replay-bundle/repo/runtime/overlay-p/m19_topk_1024_{8192 if n==262144 else 4096}.so",
                   "m8_launch",5,2)
    ref=torch.empty((m,n),device=q.device)
    invoke(original,[q,k,sf,w,ks,ke,ref],[m,n,n,split,0])
    gold=torch.empty((m,512),device=q.device,dtype=torch.int32)
    invoke(m19,[ref,ke,ks,gold,None],[m,n])
    expected=gold.sort(1).values
    raw=torch.arange(n,device=q.device)
    permutation=torch.where(raw<span,(raw%4096)*stride+raw//4096,raw)
    assert torch.equal(raw,permutation.sort().values)
    if chunk:
        ranks=[64 if n<=65536 else 48 if n<=131072 else 32]*4
        if tight:
            ranks=[56 if n<=65536 else 36 if n<=131072 else 24]*4
        if split_test:
            assert tight
            ranks=[ranks[0]]*len(plans)
        if variants:
            assert tight and not split_test
            ranks=[ranks[0]]*len(variants)
    elif grid:
        ranks=[64 if n<=65536 else 48 if n<=131072 else 32]*12
    else:
        ranks=[96,64,48,32] if kind=="normal" else [64]
    for trial,rank in enumerate(ranks):
        group=(0,16,64,128,256,512)[trial//2] if grid else 0
        order=(trial%2)+group*2 if grid else 0
        suffix="_tails" if m%32 or n%128 else ""
        family="live" if "live" in sys.argv else "fast"
        if grid: family="grid"
        fn=function(f"build/libr8_{family}{rank}{suffix}.so","r8_checked",13,6)
        if chunk:
            undo=variants[trial] if variants and variants[trial] in ("undo","hold4","hold8","hold12") else ""
            if undo:
                merged=function(f"build/libr8_{undo}.so","r8_undo",7,3)
            cut=16384 if split_test or variants else (0,8192,16384,32768)[trial]
            kind_name="part" if tight and n<=(131072 if split_test or variants else 65536) else part_kind
            if variants and variants[trial]!="ref" and not undo:
                kind_name=variants[trial]
            part=function(f"build/libr8_{kind_name}{rank}{suffix}.so","r8_chunk",13,8)
            order=int(n==262144)
            if split_test:
                early,late,seq=plans[trial]
                if seq>=0:
                    order=seq
        def pack(qp,kp,sp,wp,*args):
            wt=torch.nn.functional.pad(w,(0,0,0,-len(w)%32)) if len(w)%32 else w
            wt=wt.view(-1,32,32).transpose(1,2).contiguous()
            if chunk and cut:
                packed=(qp,kp,sp,wt.data_ptr(),ke.data_ptr(),*args[:-1])
                if split_test:
                    rc=part(*packed[:-2],early,int(n==262144),4096,cut,args[-1])
                    return rc or part(*packed[:-2],late,order,cut,n,args[-1])
                rc=part(*packed,4096,cut,args[-1])
                return rc or part(*packed,cut,n,args[-1])
            return fn(qp,kp,sp,wt.data_ptr(),ke.data_ptr(),*args)
        cap=n if kind=="ties" else max(8192,n//16)
        if tight and kind!="ties":
            cap=max(4096,n//32)
        paired=variants and variants[trial]=="pair"
        chooser=function("build/libr8_aos_select.so","r7_track",5,2) if paired else select
        def issue(fn,values,ids,used,out,status,cap):
            if chunk and undo:
                invoke(merged,[values,ids,used,out,status,ks,ke],[m,cap,stride])
                return out,status,used,values,ids
            out.fill_(-1)
            invoke(fn,[values,ids,used,out,status],[m,cap])
            invoke(restore,[out,ks,ke,status],[m,stride])
            return out,status,used,values,ids
        def run(audit=False):
            invoke(spread,[k,sf,k2,s2],[n,stride])
            buffers=None
            if paired:
                pairs=torch.empty((m,cap,2),device=q.device,dtype=torch.float32)
                buffers=(torch.empty((m,4096),device=q.device,dtype=torch.float32),
                         pairs[:,:,0],pairs.view(torch.int32)[:,:,1])
            o,st,c,v,ix=cp8_compact.select(q,k2,s2,w,ks,ke,original,pack,split,order,4096,cap,
                                          selector=chooser,repair=m19,defer=issue,buffers=buffers)
            code,repaired=st[:2].tolist()
            if replay and code==8 and 0<repaired<=32:
                rows=st[2:2+repaired]
                masked=torch.full((repaired,n),-torch.inf,device=q.device)
                invoke(scatter,[v,ix,c,rows,masked],[repaired,cap,n,stride])
                tmp=torch.empty((repaired,512),device=q.device,dtype=torch.int32)
                invoke(m19,[masked,ke.index_select(0,rows),ks.index_select(0,rows),tmp,None],
                       [repaired,n])
                o.index_copy_(0,rows.long(),tmp)
                code=0
            elif code in (8,264) and 0<repaired<=32:
                cp8_compact.repair_rows((q,k,sf,w,ks,ke),st[2:2+repaired],o,original,m19)
                code=0
            if audit:
                assert torch.equal(k2,k[permutation]) and torch.equal(s2,sf[permutation])
                if kind=="invalid":
                    assert code&128
                elif not code:
                    assert torch.equal(o.sort(1).values,expected)
                    if kind!="normal":
                        assert repaired==32
                    for off in range(0,m if not grid or not trial else 0,128):
                        sl=slice(off,off+128)
                        mask=torch.arange(cap,device=q.device)[None,:]<c[sl,None]
                        got=ref[sl].gather(1,permutation[ix[sl].masked_fill(~mask,0).long()])
                        assert torch.equal(v[sl][mask].view(torch.int32),got[mask].view(torch.int32))
                return code,repaired,int(c.min()),int(c.max())
        code,rep,lo,hi=run(True)
        if chunk:
            if not trial:
                control=(code,rep,lo,hi)
            assert control==(code,rep,lo,hi)
            if variants:
                assert kind=="invalid" or not code
                print("PART",m,n,kind,variants[trial],rank,lo,hi,rep,code,measure(run) if not code else 0,flush=True)
                continue
            if split_test:
                assert not code
                print("SPLITS",m,n,early,late,order,rank,lo,hi,rep,measure(run),flush=True)
                continue
            assert kind=="invalid" or not code
            print("CHUNK",m,n,kind,cut,rank,lo,hi,rep,code,measure(run) if not code else 0,flush=True)
            continue
        print("GRID" if grid else "SPREAD",m,n,order if grid else kind,rank,cap,lo,hi,rep,code,measure(run) if not code else 0,flush=True)


torch.manual_seed(8519)
for kind in (() if grid or split_test else ("under","ties","invalid")):
    check(32,65536,kind)
for m,n in ((3962,65000),(4096,65536),(3828,130000),(4096,131072),(4096,262144)):
    check(m,n,"normal")

"""One short, fixed workload per rocprof group. Never use these timings as benchmarks."""
import os
from pathlib import Path
import subprocess
import sys


def launch(version):
    here=Path(__file__).resolve()
    out=Path("build",f"r8-pmc-{os.environ['SLURM_JOB_ID']}").resolve()
    out.mkdir()
    prof="/public/software/compiler/dtk-26.04/rocprofiler/bin/rocprof"
    subprocess.run([prof,"-i",str(here.with_name("counters.txt")),"-d",str(out),
                    "-o",str(out/"measured.csv"),sys.executable,str(here),"collect",version],check=True)
    print("RESULT",out,list(out.glob("*.csv")))
    assert (out/"measured.csv").stat().st_size>100


def collect(version):
    import torch
    from smoke import function,invoke
    import cp8_compact,cp8_query,cp8_fusion
    from test_compact import inputs,original
    torch.manual_seed(831)
    copy=function("build/libr8_ceil.so","measure_roof",2,2)
    a=torch.empty(512*1024**2,dtype=torch.uint8,device="cuda").random_(256)
    b=torch.empty_like(a)
    for _ in range(2):
        invoke(copy,[a,b],[len(a)//32768,2])
    assert torch.equal(a,b)
    del a,b
    m,n=4096,65536
    q,k,sf,w,ks,ke=inputs(m,n)
    select=function("build/libr7_select.so","r7_track",5,2)
    m19=function("../replay-bundle/repo/runtime/overlay-p/m19_topk_1024_4096.so","m8_launch",5,2)
    ref=None
    trial={"A":"r8_refine_w","B":"r8_guard_w","C":"r8_live64","F":"r8_part56"}[version]
    for lib in ("r7_rotcompact",trial):
        split=lib=="r8_part56"
        sampled=split or lib=="r8_live64"
        if lib=="r8_guard_w":
            select=function("build/libr8_bins4.so","r7_track",5,2)
        checked=lib=="r8_guard_w" or sampled
        entry="r8_chunk" if split else "r8_checked" if checked else "r7_compact"
        fn=function("build/lib"+lib+".so",entry,13 if checked else 12,8 if split else 6)
        def pack(qp,kp,sp,wp,*args):
            wt=w.view(-1,32,32).transpose(1,2).contiguous() if lib.startswith("r8") else w
            if split:
                ptrs=(qp,kp,sp,wt.data_ptr(),ke.data_ptr(),*args[:-1])
                rc=fn(*ptrs,4096,16384,args[-1])
                return rc or fn(*ptrs,16384,n,args[-1])
            if checked:
                return fn(qp,kp,sp,wt.data_ptr(),ke.data_ptr(),*args)
            return fn(qp,kp,sp,wt.data_ptr(),*args)
        if sampled:
            layout="build/libr8_spread_twin.so" if split else "build/libr8_spread.so"
            shuffle=function(layout,"r8_spread",4,2)
            restore=function(layout,"r8_restore",4,2)
            select=function("build/libr8_resample.so","r7_track",5,2)
            step=(n-16384)//4096
            keys,scale=torch.empty_like(k),torch.empty_like(sf)
            invoke(shuffle,[k,sf,keys,scale],[n,step])
            def issue(fn,v,i,c,out,flags,cap):
                out.fill_(-1)
                invoke(fn,[v,i,c,out,flags],[m,cap])
                invoke(restore,[out,ks,ke,flags],[m,step])
                return out,flags
            capacity=max(4096,n//32) if split else n//8
            out,flags=cp8_compact.select(q,keys,scale,w,ks,ke,original,pack,16,0,4096,capacity,
                                          selector=select,repair=m19,defer=issue)
            status,count=flags[:2].tolist()
            if status==8 and 0<count<=32:
                cp8_compact.repair_rows((q,k,sf,w,ks,ke),flags[2:2+count],out,original,m19)
                status=0
        else:
            out,status=cp8_compact.select(q,k,sf,w,ks,ke,original,pack,16,0,16384,n//8,
                                          selector=select,repair=m19)
        assert not status
        picked=out.sort(1).values
        if ref is not None:
            assert torch.equal(picked,ref)
        ref=picked
    def rnd(*shape):
        return torch.rand(shape,device="cuda")
    def ints(*shape):
        return torch.randint(-100,101,shape,dtype=torch.int8,device="cuda")
    a,w,sx,sw=ints(m,1280),ints(32768,1280),rnd(m),rnd(32768)
    pos=torch.arange(m,device="cuda")
    table=rnd(m,32,2)
    out=torch.empty((m,32768),dtype=torch.bfloat16,device="cuda")
    cp8_query.expand[(m//256*256,)](a,w,sx,sw,out,pos,table,m,256,128,64,True,2,2,
                                    num_warps=8,num_stages=2)
    x,w,sx,sw=ints(m,8,4096),ints(8192,4096),rnd(m,8),rnd(8192)
    oa=torch.empty((m,8192),dtype=torch.bfloat16,device="cuda")
    cp8_fusion.grouped_mm[(m//128*8,8)](x,w,oa,sx,sw,m,128,128,128,True,num_warps=8,num_stages=2)
    cp8_fusion.requant_bf16[(m,)](oa,ints(m,8192),rnd(m),num_warps=8,num_stages=1)
    torch.cuda.synchronize()
    print("COLLECT_OK",flush=True)


if __name__=="__main__":
    version=sys.argv[-1] if len(sys.argv)>1 else "A"
    assert version in ("A","B","C","F")
    collect(version) if sys.argv[1:2]==["collect"] else launch(version)

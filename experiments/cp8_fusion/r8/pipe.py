"""Synthetic 5-stage replay with fixed SWA cache and input projection operands."""
import statistics
import torch
import lightop
import cp8_r4
import cp8_fusion
import cp8_tune
import cp8_query
from cp8_r6 import fast


def run(t):
    def new(*shape,dtype=torch.bfloat16):
        return torch.empty(shape,device="cuda",dtype=dtype)
    def ints(*shape):
        return torch.randint(-40,41,shape,device="cuda",dtype=torch.int8)
    def scale(*shape):
        return torch.rand(shape,device="cuda")/100
    # WqA input is prequantized. Synthetic, independently supplied KV models
    # a ready cache, so no CP, KV writer or per-layer Indexer cost is implied.
    x,sx=ints(t,5120),scale(t)
    a,sa=ints(1792,5120),scale(1792)
    b,sb=ints(32768,1280),scale(32768)
    w,sw=ints(8192,4096),scale(8192)
    v,sv=ints(5120,8192),scale(5120)
    norm=new(1280).fill_(1)
    kv=new(t+127,512).normal_()
    pos=torch.arange(t,device="cuda")
    ids=(pos[:,None]+torch.arange(128,device="cuda")).int()
    theta=torch.rand((t,32),device="cuda")
    table=torch.stack([theta.cos(),theta.sin()],-1)
    qa=new(t,1792)
    y=new(t,1280)
    u=ints(t,1280)
    su=scale(t,1)
    q=new(t,64,512)
    packed=ints(t,8,4096)
    sc=scale(t,8)
    mx,lse=scale(t,64),scale(t,64)
    oa=new(t,8192)
    ox=ints(t,8192)
    so=scale(t)
    ob=new(t,5120)
    buffers=(qa,y,u,su,q,packed,sc,mx,lse,oa,ox,so,ob)
    flash=cp8_r4.library("split")
    main=torch.cuda.current_stream()
    aux=torch.cuda.Stream()
    def input_projection(r,n):
        fast(cp8_tune.linear,(n//128*14,),(x[r],a,sx[r],sa,qa[r],n,1792,5120,128,128,128,0,1),
             5,num_warps=8,num_stages=2)
        y[r].copy_(qa[r,:1280])
        lightop.op.rms_norm_dynamic_per_token_quant_sglang(
            u[r],y[r],norm,su[r],1.e-6,None,True,-1.,None,None,True,None)
    def expand(r,n):
        fast(cp8_query.expand,(n//128*128,),(u[r],b,su[r],sb,q[r],pos[r],table,n,128,256,64,True,2,2),
             7,num_warps=8,num_stages=2)
    def attend(r,n):
        rc=flash(pos[r].data_ptr(),table.data_ptr(),sc[r].data_ptr(),q[r].data_ptr(),kv.data_ptr(),
                 ids[r].data_ptr(),None,None,packed[r].data_ptr(),mx[r].data_ptr(),lse[r].data_ptr(),
                 n,len(kv),128,512**-0.5,torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(rc)
    def reduce_heads(r,n):
        fast(cp8_fusion.grouped_mm,(n//128*8,8),(packed[r],w,oa[r],sc[r],sw,n,128,128,128,True),
             5,num_warps=8,num_stages=2)
        fast(cp8_fusion.requant_bf16,(n,),(oa[r],ox[r],so[r]),3,num_warps=8,num_stages=1,
             enable_fp_fusion=False)
    def output(r,n):
        fast(cp8_tune.linear,(n//128*40,),(ox[r],v,so[r],sv,ob[r],n,5120,8192,128,128,128,0,0),
             5,num_warps=8,num_stages=2)
    def project(r,n):
        reduce_heads(r,n)
        output(r,n)
    def pipeline(n,mode):
        if mode:
            aux.wait_stream(main)
        for lo in range(0,t,n):
            r=slice(lo,lo+n)
            input_projection(r,n)
            expand(r,n)
            if mode==2:
                attend(r,n)
            if mode:
                aux.wait_stream(main)
                with torch.cuda.stream(aux):
                    if mode==1:
                        attend(r,n)
                    project(r,n)
            else:
                attend(r,n)
                project(r,n)
        if mode:
            main.wait_stream(aux)
    pipeline(t,0)
    gold=[z.clone() for z in buffers]
    cases=[(t,0)]+[(n,j) for n in (t//2,t//4) for j in range(3)]
    for n,j in cases:
        for z in buffers:
            z.zero_()
        pipeline(n,j)
        for i,(z,ref) in enumerate(zip(buffers,gold)):
            assert torch.equal(z.view(torch.uint8),ref.view(torch.uint8)), (n,j,i,int((z!=ref).sum()))
    timings={k:[] for k in cases}
    for rnd in range(17):
        for k in cases[rnd%len(cases):]+cases[:rnd%len(cases)]:
            a0,a1=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a0.record()
            pipeline(*k)
            a1.record()
            a1.synchronize()
            if rnd>=2:
                timings[k].append(a0.elapsed_time(a1))
    for k in cases:
        print("PIPE",t,*k,round(statistics.median(timings[k]),6))
    for n in (t,t//2,t//4):
        stages=[]
        for repeat in range(15):
            values=[0.]*5
            for lo in range(0,t,n):
                events=[torch.cuda.Event(enable_timing=True) for _ in range(6)]
                events[0].record()
                for i,fn in enumerate((input_projection,expand,attend,reduce_heads,output)):
                    fn(slice(lo,lo+n),n)
                    events[i+1].record()
                events[-1].synchronize()
                for i in range(5):
                    values[i]+=events[i].elapsed_time(events[i+1])
            stages.append(values)
        print("STAGE",t,n,*[round(statistics.median(col),6) for col in zip(*stages)])


torch.manual_seed(890)
for t in (4096,2048,1024):
    run(t)

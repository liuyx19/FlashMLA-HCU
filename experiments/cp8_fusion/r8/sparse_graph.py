"""Isolated LightOP MXFP4 graph with synthetic single-request page tables."""
import sys
import torch
from lightop.attention import mqa
from test_compact import measure
import cp8_r8_sparse
import cp8_r8


def trial(m,width):
    dev="cuda"
    ctx=8192
    blocks=ctx//8
    table=torch.polar(torch.ones((ctx*2,32),device=dev),torch.rand((ctx*2,32),device=dev))
    def data():
        q=torch.randn((m,32,128),device=dev,dtype=torch.bfloat16)
        w=torch.randn((m,32),device=dev,dtype=torch.bfloat16)
        pos=torch.arange(ctx*2-m,ctx*2,device=dev)
        cand=torch.stack([torch.randperm(blocks,device=dev,dtype=torch.int32)[:width] for _ in range(m)])
        # Each physical page keeps 64 K payloads followed by the uint8 exponent scales.
        k=torch.randint(120,128,(512,64,1,68),device=dev,dtype=torch.uint8)
        k.view(512,-1)[:,:4096].random_(256)
        mapping=torch.arange(32768,dtype=torch.int32,device=dev).view(1,-1)
        req=torch.zeros(1,dtype=torch.int64,device=dev)
        return q,w,pos,cand,k,mapping,req
    staged=data()
    q,w,pos,cand,k,mapping,req=staged
    page=k.shape[1]
    assert page==64 and ctx%page==0
    flags=torch.empty(m,device=dev,dtype=torch.int32)
    native=mqa._native_prefill_fusion_backend()
    p,sf,ws,lens,valid,pairs,zeros,ids,pt=native.prefill_sparse_native_prepare_query(
        q,w,table,pos,64,0.03,2,width,True,cand,mapping,req,ctx,page,flags,8)
    print("META",m,width,*[(tuple(x.shape),int(x.min()),int(x.max()))
           for x in (lens,valid,ids,pt)],flush=True)
    assert pt.numel()==ctx//page and int(pt.min())>=0 and int(pt.max())<k.shape[0]
    assert int(lens.max())<=ctx and int(valid.max())<=width*8
    assert int(ids.max())<blocks and int(ids.min())>=-1
    if "run" not in sys.argv:
        return
    outputs=[torch.empty((m,512),device=dev,dtype=torch.int32) for _ in range(2)]
    ref=[torch.empty_like(o) for o in outputs]
    def run(arg=staged,out=outputs):
        q,w,pos,cand,k,mapping,req=arg
        mqa.prefill_sparse_mqa_fused(q,w,table,pos,weight_scale=0.03,rope_dim=64,
            k_cache=k,req_to_token=mapping,request_pool_indices=req,
            context_lens_per_request=[ctx],rows_per_request=[m],request_block_ids=[cand],
            compress_ratio=2,page_size=page,num_max_sparse_blocks=width,index_topk=512,
            out_page_indices=out[0],out_raw_indices=out[1],budget_bytes=1<<30)
    cp8_r8.active=True
    for _ in range(3):
        run()
    torch.cuda.synchronize()
    print("EAGER_OK",m,width,flush=True)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        run()
    graph.replay()
    torch.cuda.synchronize()
    print("GRAPH_OK",m,width,flush=True)
    fresh=data()
    def bind(full):
        for i,(a,b) in enumerate(zip(staged,fresh)):
            if full or i!=4:
                a.copy_(b)
        graph.replay()
    for _ in range(5):
        cp8_r8.active=False
        run(fresh,ref)
        cp8_r8.active=True
        bind(True)
        for a,b in zip(ref,outputs):
            assert torch.equal(a,b) and int((a>=0).sum())>0
        fresh=data()
    bind(True)
    print("SPARSE_GRAPH",m,width,staged[4].numel(),measure(run),measure(graph.replay),
          measure(lambda:bind(False)),measure(lambda:bind(True)),flush=True)


torch.manual_seed(817)
cp8_r8_sparse.install()
with torch.cuda.stream(torch.cuda.Stream()):
    for t in (1,3,8,16):
        for width in (128,512):
            trial(t,width)

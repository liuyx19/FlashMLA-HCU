"""Synthetic CP8 key sharding. Excludes projection and score cost."""
import os
import statistics
import torch
import torch.distributed as dist


def experiment(m,n):
    rank=dist.get_rank()
    # Each rank holds one key shard. Permute all logical IDs to get exactly
    # representable, distinct FP32 scores and a closed-form dense reference.
    device="cuda"
    order=25033
    start=rank*n//8
    row=torch.arange(8*m,device=device,dtype=torch.long)
    logical=torch.arange(start,start+n//8,device=device)
    partial=torch.empty((8*m,513,2),device=device,dtype=torch.int32)
    for lo in range(0,len(row),256):
        s=slice(lo,lo+256)
        scores=((logical[None,:]*order+row[s,None]*7)%n).float()
        vals,idx=scores.topk(513)
        partial[s,:,0]=vals.view(torch.int32)
        partial[s,:,1]=(idx+start).int()
    gathered=torch.empty_like(partial)
    qpack=torch.full((m,32*128*2+32*4+8),rank,device=device,dtype=torch.uint8)
    allq=torch.empty((m*8,qpack.shape[1]),device=device,dtype=qpack.dtype)

    def merge():
        pairs=gathered.view(8,m,513,2).transpose(0,1).reshape(m,-1,2)
        values,indices=pairs[...,0].view(torch.float32).topk(513)
        selected=pairs[...,1].gather(1,indices[:,:512])
        return selected,values[:,511]==values[:,512]

    def exchange():
        dist.all_to_all_single(gathered,partial)

    def inputs():
        dist.all_gather_into_tensor(allq,qpack)

    inputs()
    exchange()
    selected,tie=merge()
    gold=torch.arange(n-1,n-513,-1,device=device)
    expected=((gold[None,:]-7*row[rank*m:rank*m+m,None])*pow(order,-1,n))%n
    assert torch.equal(selected.long(),expected) and not bool(tie.any())
    assert torch.equal(allq[:,0].long(),row//m)
    gathered[:, :, 0].zero_()
    assert bool(merge()[1].all())
    exchange()
    timing=[]
    for _ in range(19):
        events=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
        dist.barrier()
        events[0].record()
        inputs()
        events[1].record()
        exchange()
        events[2].record()
        merge()
        events[3].record()
        events[3].synchronize()
        vals=[a.elapsed_time(b) for a,b in zip(events,events[1:])]
        time=torch.tensor(vals+[events[0].elapsed_time(events[3])],device=device)
        dist.all_reduce(time,op=dist.ReduceOp.MAX)
        timing.append(time.tolist())
    if not rank:
        print("SHARD",m,n,7*qpack.numel(),7*m*513*8,
              *[round(statistics.median(v),6) for v in zip(*timing[4:])],flush=True)


if __name__=="__main__":
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend="nccl")
    try:
        assert dist.get_world_size()==8
        for shape in ((16,65536),(1024,262144),(4096,131072),(4096,262144)):
            experiment(*shape)
    finally:
        dist.destroy_process_group()

"""Independent checks for resident Top-K, index publication and page counting."""
from pathlib import Path
import sys
import torch
from smoke import function,invoke
from test_compact import measure
sys.path.insert(0,str(Path("s4b-attention-8rank/python").resolve()))
import cp8_r7
import cp8_r7_pages

torch.manual_seed(1709)
dev="cuda"
integer=dict(device=dev,dtype=torch.int32)
dense=function("build/libr7_dense.so","r7_dense",5,3)
m19=function("../replay-bundle/repo/runtime/overlay-p/m19_topk_1024_4096.so","m8_launch",5,2)


def pages():
    for dtype in (torch.int32,torch.int64):
        for pages in (1,63,65,2522,32768):
            for num in (0,1,509,16384):
                x=torch.randint(-100,pages*128+200,(num,),dtype=dtype,device=dev)
                mask=cp8_r7_pages.mark(x,128,pages)
                exp=torch.zeros(pages,**integer)
                good=(x>=0)&(x<128*pages)
                exp.scatter_add_(0,x[good].long()//128,torch.ones_like(x[good],dtype=torch.int32))
                assert torch.equal(exp,mask)
                for size in (1,65,pages+3):
                    out=cp8_r7_pages.compact(mask,size)
                    ref=torch.nonzero_static(mask,size=size,fill_value=-1).flatten()
                    assert torch.equal(out,ref)
    print("PAGES_OK")


def run(m,n):
    x=torch.randn((m,n),device=dev)
    lengths=n-torch.arange(m,**integer)%32
    start=torch.zeros_like(lengths)
    x.masked_fill_(torch.arange(n,device=dev)[None,:]>=lengths[:,None],-torch.inf)
    out=torch.empty((m,512),**integer)
    ref=torch.empty_like(out)
    status=torch.zeros(m+2,**integer)
    def base():
        invoke(m19,[x,lengths,start,ref,None],[m,n])
    base()
    gold=x.topk(513,dim=1)
    ties=(gold.values[:,511]==gold.values[:,512])
    for threads in ([1024] if n==65536 else [512,1024]):
        def trial():
            status.zero_()
            invoke(dense,[x,lengths,start,out,status],[m,n,threads])
        trial()
        reason,count=status[:2].tolist()
        assert reason==8*int(ties.any()) and count==int(ties.sum()),(reason,count)
        assert torch.equal(status[2:2+count].sort().values,ties.nonzero().flatten().int())
        positions=out.sort(1).values
        assert torch.equal(positions[~ties],gold.indices[~ties,:512].sort(1).values.int())
        assert torch.equal(positions[~ties],ref[~ties].sort(1).values)
        print("DENSE_OK",m,n,threads,count,measure(base),measure(trial))
    for dt in (torch.int32,torch.int64):
        slots=torch.randperm(n,device=dev,dtype=dt)
        raw=torch.full((m,576),-1,**integer)
        dest=torch.full((m,640),-1,**integer)
        def publish():
            assert cp8_r7.publish_hip(out,slots,dest[:,:512],raw[:,:512])
        publish()
        assert torch.equal(dest[:,:512],slots[positions.long()].int())
        assert torch.equal(raw[:,:512],positions)
        assert (raw[:,512:]==-1).all() and (dest[:,512:]==-1).all()
        print("PUBLISH_OK",m,n,dt,measure(publish))
    lengths[0]=511
    start[1]=1
    x[2].zero_()
    x[3,2]=float("nan")
    trial()
    assert int(status[0])&13==13
    print("DENSE_GUARDS_OK",m,n)


if __name__=="__main__":
    pages()
    for n in (8192,16384,32768,65536):
        run(4096,n)

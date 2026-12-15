"""Guarded integer dots vs the original BF16 scorer, including residue cases."""
import sys
import torch
from smoke import function,invoke
from test_compact import original,measure


def test(m,n,shards,mode,rate):
    def empty(shape,dtype):
        return torch.empty(shape,device="cuda",dtype=dtype)
    k=empty((n,64),torch.uint8).random_(256)
    sf=empty((n,4),torch.uint8).random_(123,126).view(torch.int32)
    q=empty((m,32,128),torch.int32).random_(-12,13).bfloat16()
    q[...,0]=12.
    if rate:
        q.view(-1,128)[::rate,1]=0.03125
    w=torch.randn((m,32),device="cuda")/100
    start=torch.zeros((m,),device="cuda",dtype=torch.int32)
    stop=n-torch.arange(m,device="cuda",dtype=torch.int32)%500
    gold=empty((m,n),torch.float32)
    output=torch.empty_like(gold)
    ref=lambda:invoke(original,[q,k,sf,w,start,stop,gold],[m,n,n,shards,mode])
    ref()
    a=empty(q.shape,torch.int8)
    rem=torch.empty_like(a)
    b=empty((n,128),torch.int8)
    ew=torch.empty_like(w)
    ek=torch.empty((n,),device="cuda")
    mask=empty((m//32,),torch.int32)
    flag=torch.zeros_like(start[:1])
    for name in sys.argv[1:] or ["exact"]:
        encode=function(f"build/libr8_{name}.so","r8_encode",11,2)
        score=function(f"build/libr8_{name}.so","r8_exact",8,3)
        def pack():
            invoke(encode,[q,k,sf,w,a,rem,b,ew,ek,mask,flag],[m,n])
        def call():
            invoke(score,[a,rem,b,ew,ek,mask,stop,output],[m,n,shards])
        def run():
            pack()
            call()
        run()
        assert not int(flag),int(flag)
        bad=gold.view(torch.int32)!=output.view(torch.int32)
        count=int(bad.sum())
        if count:
            r,c=bad.nonzero()[0].tolist()
            print("DIFF",name,count,r,c,float(gold[r,c]),float(output[r,c]))
        assert count==0
        print("EXACT",m,n,rate,name,int((mask!=0).sum()),measure(ref),measure(pack),
              measure(call),measure(run),flush=True)
        if m==128:
            saved=q[0,0,1].clone()
            for invalid in (float("nan"),float("inf"),0.00390625):
                q[0,0,1]=invalid
                pack()
                assert int(flag)==64
                flag.zero_()
            q[0,0,1]=saved
            old=sf[0,0].clone()
            sf[0,0]=0
            pack()
            assert int(flag)==64
            sf[0,0]=old
            flag.zero_()


torch.manual_seed(812309)
for shape in [(128,4096,2,1,0),(128,4096,2,1,17),(1024,262144,8,1,0),
              (1024,262144,8,1,99),(2048,131072,8,0,99),(4096,65536,16,0,99)]:
    test(*shape)

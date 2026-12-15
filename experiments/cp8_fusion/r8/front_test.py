"""Exercise graph replay with fresh pointers, including weights and positional data."""
import lightop
import torch
from smoke import function, invoke
from cp8_r2 import measure
from cp8_r8_graph import Front

torch.manual_seed(64211)
a_op=function("build/libr8_joint.so","r8_input",6,1)
b_op=function("build/libr8_tail.so","r8_tail",7,3)
i_op=function("build/libr8_joint.so","r8_index",5,1)


def test(t,index):
    def sample():
        def mat(k,n):
            return torch.randint(-127,128,(n,k),device="cuda",dtype=torch.int8),torch.rand(n,device="cuda")*0.01
        x=torch.randn((t,5120),device="cuda",dtype=torch.bfloat16)
        pos=torch.randperm(128,device="cuda")[:t]
        freq=torch.randn((128,32,2),device="cuda")
        w=torch.randn((1280,),device="cuda",dtype=torch.bfloat16)
        return (x,*mat(5120,1792),*mat(1280,32768),*(mat(1280,4096) if index else (None,None)),pos,freq,w)
    pool=[sample() for _ in range(3)]
    graph=Front(pool[0][0],1e-6,index)
    def original(j):
        x,a,sa,b,sb,i,si,p,f,norm=pool[j]
        y=x.new_empty((t,1792))
        qa=x.new_empty(x.shape,dtype=torch.int8)
        sx=x.new_empty((t,1),dtype=torch.float32)
        invoke(a_op,[x,qa,sx,a,sa,y],[t])
        q=y[:,:1280].contiguous()
        kv=y[:,1280:]
        qb=x.new_empty(q.shape,dtype=torch.int8)
        sy=torch.empty_like(sx)
        lightop.op.rms_norm_dynamic_per_token_quant_sglang(
            qb,q,norm,sy,1e-6,None,True,-1.,None,None,True,None)
        z=torch.empty_like(graph.head)
        invoke(b_op,[qb,b,sy,sb,z,p,f],[t,1280,3])
        ix=None
        if index:
            ix=torch.empty_like(graph.index)
            invoke(i_op,[qb,i,sy,si,ix],[t])
        return qa,sx,q,kv,qb,sy,z,ix
    def call(j,capture):
        graph.bind(*pool[j])
        if capture:
            graph.graph.replay()
        else:
            graph.compute()
        return graph.a,graph.s,graph.q,graph.kv,graph.y,graph.sy,graph.head,graph.index
    call(0,False)
    torch.cuda.synchronize()
    graph.capture()
    for i in range(12):
        j=i%len(pool)
        ref=original(j)
        for mode in (False,True):
            call((j+1)%len(pool),mode)
            for k,(a,b) in enumerate(zip(ref,call(j,mode))):
                if a is not None:
                    assert torch.equal(a.view(torch.uint8),b.view(torch.uint8)),(k,t,index,i,mode)
    print("FRONT",t,int(index),graph.bytes,measure(lambda:original(0)),
          measure(lambda:call(0,False)),measure(lambda:call(0,True)))
    torch.cuda.synchronize()


for t in (1,3,8,16):
    for index in (False,True):
        test(t,index)

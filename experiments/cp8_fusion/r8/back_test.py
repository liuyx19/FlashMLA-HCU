"""Test graph replay with dynamic operands and stream-owned output scratch."""
import torch
from smoke import function,invoke
from test_compact import measure

eager=function("build/libr8_joint.so","r8_output",10,1)
bind=function("build/libr8_back.so","r8_back_set",8,0)
body=function("build/libr8_back.so","r8_back_run",4,1)


def check(m):
    def ints(*shape):
        return torch.randint(-127,128,shape,dtype=torch.int8,device="cuda")
    def bf(*shape):
        return torch.empty(shape,dtype=torch.bfloat16,device="cuda")
    def rnd(*shape):
        return torch.rand(shape,device="cuda")/128.
    def operands():
        return (ints(m,8,4096),ints(8192,4096),rnd(m,8),rnd(8192),ints(5120,8192),rnd(5120))
    def scratch():
        return (bf(m,8192),ints(m,8192),rnd(m))
    trials=[operands() for _ in range(4)]
    expected=[(*scratch(),bf(m,5120)) for _ in trials]
    for x,y in zip(trials,expected):
        invoke(eager,[*x,*y],[m])
    baseline=measure(lambda:invoke(eager,[*trials[0],*expected[0]],[m]))
    def setup():
        work=scratch()
        desc=torch.empty(7,device="cuda",dtype=torch.int64)
        dest=[bf(m,5120) for _ in trials]
        def set_args(i):
            invoke(bind,[desc,*trials[i],dest[i]],[])
        def run():
            invoke(body,[desc,*work],[m])
        set_args(0)
        run()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
            run()
        def replay(i):
            set_args(i)
            graph.replay()
        def test(i):
            replay(i)
            return [(a.view(torch.uint8)!=b.view(torch.uint8)).sum()
                    for a,b in zip((*work,dest[i]),expected[i])]
        # Keep CUDA storage alive through all uses of the raw addresses.
        return test,replay,work,desc,dest,graph,run,set_args
    streams=[torch.cuda.Stream() for _ in range(2)]
    torch.cuda.synchronize()
    programs=[]
    for s in streams:
        with torch.cuda.stream(s):
            programs.append(setup())
    bad=[]
    for j in range(20):
        for k,(p,s) in enumerate(zip(programs,streams)):
            with torch.cuda.stream(s):
                bad.extend(p[0]((j+k)%4))
    torch.cuda.synchronize()
    count=sum(map(int,bad))
    assert not count,(m,count)
    with torch.cuda.stream(streams[0]):
        p=programs[0]
        timed=measure(lambda:p[1](0))
        direct=measure(lambda:(p[7](0),p[6]()))
    print("BACK",m,count,baseline,direct,timed,flush=True)


torch.manual_seed(8413)
for m in (1,3,8,16):
    check(m)

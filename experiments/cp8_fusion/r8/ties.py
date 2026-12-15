"""Probe M19 sensitivity to replacing below-bound scores. Synthetic inputs only."""
import torch
from smoke import function, invoke
from test_compact import measure


def probe(n, rows=64):
    m19=function(f"../replay-bundle/repo/runtime/overlay-p/m19_topk_1024_{8192 if n==262144 else 4096}.so",
                 "m8_launch",5,2)
    ks=torch.zeros(rows,device="cuda",dtype=torch.int32)
    ke=n-13*torch.arange(rows,device="cuda",dtype=torch.int32)
    output=torch.empty((rows,512),device="cuda",dtype=torch.int32)
    def choose(x):
        invoke(m19,[x,ke,ks,output,None],[rows,n])
        return output.sort(1).values

    for width in (2,7,32,480):
        x=torch.randn((rows,n),device="cuda")
        x.masked_fill_(torch.arange(n,device="cuda")[None,:]>=ke[:,None],-torch.inf)
        values,positions=x.topk(3073,dim=1)
        start=512-width//2
        x.scatter_(1,positions[:,start:start+width],values[:,511:512].expand(-1,width))
        result=choose(x)
        jitter=(choose(x)!=result).any(1)
        for count in (1024,2048,3072):
            masked=x.masked_fill(x<values[:,count-1:count],-torch.inf)
            selected=choose(masked)
            different=(selected!=result).any(1)
            loss=(x.gather(1,result.long()).sort(1).values!=x.gather(1,selected.long()).sort(1).values)
            print("M19TIE",n,rows,width,count,int(jitter.sum()),int(different.sum()),int(loss.any(1).sum()),
                  measure(lambda:invoke(m19,[x,ke,ks,output,None],[rows,n])),
                  measure(lambda:invoke(m19,[masked,ke,ks,output,None],[rows,n])),flush=True)


torch.manual_seed(75302)
for width in (65000,65536,130000,131072,262144):
    probe(width)

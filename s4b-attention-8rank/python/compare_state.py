"""Compare the tensor state consumed by subsequent attention invocations."""
import os
import torch
from chain_codec_v8 import fields

def tensors(root):
 result={};seen=set()
 def visit(value,path):
  if isinstance(value,torch.Tensor):result[path]=value;return
  if value is None or isinstance(value,(bool,int,float,str,bytes,torch.dtype,torch.device)):return
  if id(value) in seen:return
  seen.add(id(value))
  if isinstance(value,dict):
   for k,v in sorted(value.items(),key=lambda z:repr(z[0])):visit(v,path+'['+repr(k)+']')
  elif isinstance(value,(list,tuple)):
   for i,v in enumerate(value):visit(v,path+'['+str(i)+']')
  else:
   for k,v in sorted(fields(value).items()):visit(v,path+'.'+k)
 visit(root,'state');return result

def compare(actual,expected):
 a=tensors(actual);b=tensors(expected);failures=[];total_bytes=0
 for path in sorted(set(a)|set(b)):
  if path not in a or path not in b:
   failures.append(dict(path=path,reason='missing-tensor'));continue
  x,y=a[path],b[path]
  if x.shape!=y.shape or x.dtype!=y.dtype:
   failures.append(dict(path=path,reason='shape-or-dtype',actual=str((x.shape,x.dtype)),expected=str((y.shape,y.dtype))));continue
  xb=x.detach().contiguous().reshape(-1).view(torch.uint8);yb=y.detach().contiguous().reshape(-1).view(torch.uint8)
  total_bytes+=xb.numel();bad=0
  spans=[]
  for start in range(0,xb.numel(),4*1024**2):
   xx=xb[start:start+4*1024**2].cpu();yy=yb[start:start+4*1024**2].cpu()
   mismatch=xx!=yy
   count=int(torch.count_nonzero(mismatch))
   bad+=count
   if count and os.getenv("CP8_R7_STATE"):
    where=mismatch.nonzero().flatten()
    spans.append(dict(first=int(where[0])+start,last=int(where[-1])+start,count=count,
                      runs=1+int(torch.count_nonzero(where[1:]!=where[:-1]+1))))
  if bad:
   failure=dict(path=path,reason='different-bytes',different_bytes=bad,total_bytes=xb.numel())
   if spans:failure.update(spans=spans,dtype=str(x.dtype),shape=list(x.shape))
   failures.append(failure)
 return dict(passed=not failures,tensors=len(a),bytes=total_bytes,failures=failures)

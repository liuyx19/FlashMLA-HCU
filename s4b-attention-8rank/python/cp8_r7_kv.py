"""Diagnostics only. Retain store indices and check actual sparse reads."""
import sys
from pathlib import Path
from collections import Counter
import torch


def describe(tensor):
    flat=tensor.detach().reshape(-1).cpu()
    data=flat.tolist()
    low=Counter(i for i in data if 0<=i<128)
    nonnegative=flat[flat>=0]
    return dict(shape=list(tensor.shape),negative=len(flat)-len(nonnegative),
                minimum=int(nonnegative.min()) if len(nonnegative) else None,
                zeros=low[0],first_page=sum(low.values()),
                low_duplicates={i:n for i,n in low.items() if n>1})


def trace(fn,state):
    records=[]
    def watch(frame,event,arg):
        if event!="call":
            return
        name=frame.f_code.co_name
        if not any(key in name for key in ("extra","store","compress","write","sparse")):
            return
        for k,value in frame.f_locals.items():
            if k not in ("loc","out_loc","slots","slot_mapping","indices","locations","cache_loc",
                         "extra_indices","sparse_indices","index","kv_indices"):
                continue
            if isinstance(value,torch.Tensor) and value.dtype in (torch.int32,torch.int64):
                records.append((Path(frame.f_code.co_filename).name,name,k,value.detach().clone()))
    previous=sys.getprofile()
    sys.setprofile(watch)
    try:
        result=fn(state)
    finally:
        sys.setprofile(previous)
    core=state["backend"].forward_metadata.core_attn_metadata
    for key in ("c2_sparse_raw_indices","c2_sparse_page_indices","c2_sparse_topk_lengths"):
        val=getattr(core,key,None)
        if isinstance(val,torch.Tensor):
            records.append(("final","selection",key,val))
    return result,[dict(file=f,fn=n,parameter=k,**describe(t)) for f,n,k,t in records]

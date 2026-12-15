"""Same-input CSA diagnostics for the first warm-up only."""
import torch
import cp8_r4

rows=[]


def check(values,angular,order,outputs):
    ref=[t.clone() for t in outputs]
    for trial in range(8):
        perm=torch.full_like(order,-1)
        current=cp8_r4.packed(values,angular,perm,True)
        bf,maximum,normalizer=cp8_r4.replay_csa(values,perm)
        from r14_attention_m80_native import pack
        integers,scales=torch.empty_like(ref[0]),torch.empty_like(ref[1])
        pack(bf,integers,scales,angular,4096,len(bf))
        separate=(integers,scales,maximum,normalizer)
        if not all(torch.equal(a.view(torch.uint8),b.view(torch.uint8))
                   for a,b in zip(current,separate)):
            raise ValueError(("CSA replay mismatch",trial))
        data={}
        for name,a,b in zip(("order","int8","scales","maximum","lse"),
                            [order,*ref],[perm,*current]):
            data[name]=int((a.view(torch.uint8)!=b.view(torch.uint8)).sum())
        rows.append(data)
    # Packed uses reusable buffers. Continue the inspected forward with its original values.
    for target,value in zip(outputs,ref):
        target.copy_(value)


def take():
    if len(rows)!=8:
        raise RuntimeError(("Missing CSA repetitions",len(rows)))
    result=rows.copy()
    rows.clear()
    return result

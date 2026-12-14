"""Alternate compact-band allocation for the serialized CP8 replay."""
import torch
import cp8_r7


def layout(n,tune):
    if tune:
        # The irregular 130000-column capacity must be compatible with every
        # score write. Candidate IDs and values are separate scalar arrays.
        return (24576 if n==262144 else 20480),n//16
    return 16384,n//8


def buffers(q,first,cap):
    # Each caller publishes its band synchronously on the current stream before
    # the next call. Never share this allocation across streams or cases.
    m=len(q)
    p=m*first
    c=m*cap
    key=('band',q.device,torch.cuda.current_stream(q.device).cuda_stream)
    buf=cp8_r7.workspace.get(key)
    if buf is None or buf.numel()<p+2*c:
        buf=torch.empty(p+2*c,device=q.device,dtype=torch.float32)
        cp8_r7.workspace[key]=buf
    else:
        cp8_r7.hits.append('reuse_band')
    return buf[:p].view(m,first),buf[p:p+c].view(m,cap),buf[p+c:p+2*c].view(torch.int32).view(m,cap)

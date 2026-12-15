"""Use the existing CP process group with the original slot and stream ordering."""
import torch
import torch.distributed as dist
from sglang.srt.mem_cache.cp_cache_layer_split.broadcast import BroadcastSlots, get_attn_cp_group
import cp8_fusion
import cp8_r8 as r8


def install():
    old=BroadcastSlots.start
    if getattr(old,"_r8",False):
        return
    def start(self,kind,layer_id,tensor,owner_cp,pynccl_comm):
        if (not r8.active or not tensor.is_cuda or not tensor.is_contiguous()
                or torch.cuda.is_current_stream_capturing()):
            return old(self,kind,layer_id,tensor,owner_cp,pynccl_comm)
        cp=get_attn_cp_group()
        if (cp.pynccl_comm is not pynccl_comm or cp.world_size!=8
                or cp.rank_in_group!=pynccl_comm.rank):
            return old(self,kind,layer_id,tensor,owner_cp,pynccl_comm)
        group=cp.device_group
        with self.launch(kind,layer_id,tensor.device):
            if cp8_fusion.audit:
                check=tensor.clone()
                with pynccl_comm.change_state(enable=True):
                    pynccl_comm.broadcast(check,owner_cp)
            dist.broadcast(tensor,src=dist.get_global_rank(group,owner_cp),group=group)
            if cp8_fusion.audit:
                if not torch.equal(check.view(torch.uint8),tensor.view(torch.uint8)):
                    raise ValueError(("R8 broadcast",kind))
        r8.hits.append("bcast_"+kind+"_"+str(tensor.numel()*tensor.element_size()))
    start._r8=True
    BroadcastSlots.start=start

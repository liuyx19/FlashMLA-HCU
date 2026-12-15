"""Shorten the eager CP8 rank-major gather path for small round-robin shards."""
import torch
import cp8_fusion
import cp8_r8 as r8


def install():
    from sglang.srt.layers.utils import cp_utils as cp,hcu_cp_utils as hcu
    from sglang.srt.layers.attention.dsa.utils import is_dsa_prefill_cp_round_robin_split
    from torch.distributed.distributed_c10d import AllgatherOptions,_world
    old=cp.cp_all_gather_rerange_output
    if getattr(old,"_r8",False) or old is not hcu.cp_all_gather_rerange_output:
        return

    def run(input_tensor,cp_size,forward_batch,stream,*,chunk_large_output=False):
        x=input_tensor
        if (not r8.active or chunk_large_output or cp_size!=8 or x.dtype!=torch.bfloat16
                or not 1<=len(x)<=16 or x.numel()!=len(x)*512 or not x.is_contiguous()
                or not x.is_cuda or torch.cuda.is_current_stream_capturing()
                or not is_dsa_prefill_cp_round_robin_split()):
            if cp8_fusion.audit and r8.active:
                print("R8_CPG_ROUTE",x.shape,x.dtype,cp_size,chunk_large_output,
                       is_dsa_prefill_cp_round_robin_split(),flush=True)
            return old(x,cp_size,forward_batch,stream,chunk_large_output=chunk_large_output)
        comm=hcu.get_parallel().attn_cp_group
        group=comm.device_group
        if (comm.world_size!=cp_size or group in _world.pg_coalesce_state
                or not hasattr(group,"_allgather_base") or comm.is_symmetric_memory_enabled()
                or (comm.pynccl_comm is not None and not comm.pynccl_comm.disabled)
                or comm.pymscclpp_comm is not None or comm._has_aiter_custom_all_gather()):
            if cp8_fusion.audit:
                print("R8_CPG_ROUTE",comm.world_size,comm.is_symmetric_memory_enabled(),
                      bool(comm.pynccl_comm and not comm.pynccl_comm.disabled),
                      comm.pymscclpp_comm is not None,comm._has_aiter_custom_all_gather(),flush=True)
            return old(x,cp_size,forward_batch,stream)
        with hcu.use_symmetric_memory(comm,disabled=not hcu.is_allocation_symmetric()):
            out=x.new_empty((len(x)*cp_size,*x.shape[1:]))
        options=AllgatherOptions()
        options.asyncOp=False
        work=group._allgather_base(out,x,options)
        if work is not None:
            work.wait()
        index=getattr(forward_batch.attn_cp_metadata,"gather_index",None)
        result=out[index] if index is not None else hcu._interleave_cp_output(out,cp_size)
        if cp8_fusion.audit:
            expected=old(x,cp_size,forward_batch,stream)
            if not torch.equal(result.view(torch.int16),expected.view(torch.int16)):
                raise ValueError("CP8 gather order")
        r8.hits.append("short_gather")
        return result
    run._r8=True
    cp.cp_all_gather_rerange_output=run

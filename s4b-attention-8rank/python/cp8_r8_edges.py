"""Host and device boundaries for selected calls, only enabled in diagnostics."""
import functools
import time
import torch

edges=[]
depth=0


def watch(owner,name,label):
    fn=getattr(owner,name,None)
    if not callable(fn) or getattr(fn,"_r8_edges",False):
        return

    @functools.wraps(fn)
    def tracked(*args,**kwargs):
        global depth
        stream=torch.cuda.current_stream()
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        tag=label
        if label=="linear":
            tag+=str(args[0].shape[-1])
        record=[tag,stream.cuda_stream,depth,a,b]
        edges.append(record)
        depth+=1
        a.record(stream)
        started=time.perf_counter()
        try:
            return fn(*args,**kwargs)
        finally:
            end=time.perf_counter()
            b.record(stream)
            record.extend((started,end))
            depth-=1
    tracked._r8_edges=True
    setattr(owner,name,tracked)


def start(state,flash,scores):
    import cp8_r3,cp8_r7,cp8_compact,cp8_r4,cp8_r8_bands
    import lightop
    import lightop.kvcache
    cp8_r3.wrap=watch
    layer,backend=state["layer"],state["backend"]
    cp8_r3.profile(layer,backend,flash,scores)
    for cls,names in ((type(layer),("forward","_forward_prepare","_compute_q_a","_project_wo_a")),
        (type(backend),("_forward_low_ratio_sources_cp","_low_ratio_compress","_low_ratio_index_topk",
                        "_low_ratio_index_topk_extend","_low_ratio_index_topk_dense","_low_ratio_index_topk_chunked",
                        "_low_ratio_index_topk_decode","_low_ratio_write_group","_forward_prefill_sparse")),
        (type(getattr(layer,"indexer",None)),("queries","weights")),
        (lightop,("dsv41_mqa_prefill_metadata",)),
        (lightop.kvcache,("dsv4_dequantize_k_cache_paged_out",)),
        (type(backend.token_to_kv_pool),("wait_layer_transfer","prefetch_swa_layer","wait_swa_prefetch",
                          "get_low_ratio_index_k_fp4","get_extra_key_buffer","get_swa_key_buffer_radix",
                          "_compact_broadcast_for_read","_active_pages_for_indices","prefetch_low_ratio_extra_layer")),
        (cp8_r7,("batch_publish","publish","publish_hip")),
        (cp8_r4,("packed",)),(cp8_compact,("select","repair_rows"))):
        for name in names:
            watch(cls,name,name)
    edges.clear()


def rows(start,wall):
    assert not depth
    return [(name,s,d,start.elapsed_time(a),start.elapsed_time(b),(x-wall)*1e3,(y-wall)*1e3)
            for name,s,d,a,b,x,y in edges]

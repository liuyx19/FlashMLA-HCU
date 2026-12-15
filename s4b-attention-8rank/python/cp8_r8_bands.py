"""Drain exact CP8 bands together. No page can be consumed before all statuses pass."""
from functools import lru_cache

import torch
import cp8_compact
import cp8_r5
import cp8_r7 as base
import cp8_r8 as r8
import cp8_fusion


@lru_cache(None)
def auxiliary(device):
    return torch.cuda.Stream(device=device)


def screen(weights, tail, original, lengths, rank=None, interior=False):
    kind = r8.options.get("CP8_R8_SCORE")
    if not kind:
        return original
    if kind not in ("raw_w","pack_w","bin_w","refine_w","guard_w"):
        raise ValueError(kind)
    checked=kind=="guard_w"
    if rank:
        assert checked
        kind={"8":"fast","live":"live"}.get(r8.options.get("CP8_R8_EMIT"),"rank")+str(rank)
    api = r8.library(kind+("_tails" if tail else ""),"r8_checked" if checked else "r7_compact",
                     13 if checked else 12,6)
    cut=int(r8.options.get("CP8_R8_CHUNK","0"))
    if cut and (rank in (36,48,56,64) or (rank in (24,32) and not tail)) and kind.startswith("live"):
        from cp8_r8_prefetch import drain,pending
        family="body" if interior else "part"
        part=r8.library(family+str(rank)+("_tails" if tail else ""),"r8_chunk",13,8)
    else:
        cut=0
    def packed(q,k,sf,w,*rest):
        wt=weights
        if len(wt)%32:
            wt=torch.nn.functional.pad(wt,(0,0,0,-len(wt)%32))
        wt=wt.view(-1,32,32).transpose(1,2).contiguous()
        r8.hits.append(kind)
        if checked:
            if cut and pending.get() and rest[-5]<cut<rest[-6] and cut%128==0:
                args=(q,k,sf,wt.data_ptr(),lengths.data_ptr(),*rest[:-1])
                rc=part(*args,rest[-5],cut,rest[-1])
                if rc:
                    return rc
                drain(later=r8.options.get("CP8_R8_WAIT")=="late")
                r8.hits.append("chunk_"+str(cut))
                if interior:
                    r8.hits.append("prefix_cta")
                return part(*args,cut,rest[-6],rest[-1])
            return api(q,k,sf,wt.data_ptr(),lengths.data_ptr(),*rest)
        return api(q,k,sf,wt.data_ptr(),*rest)
    return packed


def publish(q, kv, weights, ks, ke, lengths, width, slots, pages, raw, native, post,
            offset, step, counts, unbanded=False):
    mid_mode = r8.options.get("CP8_R8_MEDIUM")
    medium = (mid_mode=="32" and width==32768) or (mid_mode=="1" and width in (32768,65536))
    exact_mid = (mid_mode=="range" and unbanded and 32768<=width<=65536
                 and 2048<=offset<=4096 and width%4==0)
    medium |= exact_mid
    if not r8.active or (not medium and width not in (130000,131072,262144)):
        return False
    from r14_attention_m19_live import launcher, spans
    k,sf = kv
    if (len(k)!=width or len(q)!=offset or counts[0]!=offset or not q.is_cuda
            or q.shape!=(offset,32,128) or weights.shape!=(offset,32)
            or k.shape!=(width,64) or sf.shape!=(width,) or slots.ndim!=1 or len(slots)<width
            or weights.dtype!=torch.float32 or q.dtype!=torch.bfloat16
            or sf.dtype!=torch.int32 or k.dtype not in (torch.uint8,torch.int8)
            or any(x.shape!=(offset,) or x.dtype!=torch.int32 for x in (ks,ke,lengths))
            or any(x.device!=q.device or not x.is_contiguous() for x in (q,k,sf,ks,ke,weights,lengths))
            or torch.cuda.is_current_stream_capturing()):
        return False
    bands = list(spans(q,width,offset,step,counts,None))
    if r8.options.get("CP8_R8_RANGE") and cp8_fusion.audit:
        from cp8_r8_trace import check_range
        check_range(q,k,sf,weights)
    if not (1 if medium else 2) <= len(bands) <= 4:
        return False
    tail = width==130000 or bool(exact_mid and (width%128 or offset%32))
    if not exact_mid and any(not (b-a in (1908,1920) if tail else (b-a,width,width) in cp8_r5.plans)
                             for a,b in bands):
        return False
    if exact_mid and bands!=[(0,offset)]:
        return False
    reference_bands=bands
    joined=r8.options.get("CP8_R8_JOIN") and not medium
    if joined:
        bands=[(0,offset)]
    stream = torch.cuda.current_stream(q.device)
    mode = r8.options["CP8_R8_BANDS_MODE"]
    other = auxiliary(q.device) if mode=="pipe" else stream
    assert mode in ("pipe","batch")
    queue = []
    m19 = launcher(1024,8192 if width==262144 else 4096)
    compact = base.library("tails" if tail else "rotcompact","r7_compact",12,6)
    selector = base.library("select","r7_track",5,2)
    bins=r8.options.get("CP8_R8_BINS")=="4"
    if bins:
        selector=r8.library("bins4","r7_track",5,2)
        r8.hits.append("select_bins4")
    rank=None
    spread=False
    sample=r8.options.get("CP8_R8_SAMPLE")
    if (sample in ("fine","safe","mild","tight") and width>=61440 and bins
            and r8.options.get("CP8_R8_SCORE")=="guard_w"
            and r8.options.get("CP8_R8_FINISH")!="1"):
        rank={"tight":(56,36,24),"fine":(64,48,32),"safe":(128,96,64),"mild":(96,64,48)}[sample][
              0 if width<=65536 else 1 if width<=131072 else 2]
        selector=r8.library("resample","r7_track",5,2)
        r8.hits.append("sample_"+str(rank))
        spread=(r8.options.get("CP8_R8_SPREAD")=="1" and len(bands)==1 and
                stream==other and not k.data_ptr()%16)
    keys,scales=k,sf
    spread_lib="spread_bound" if r8.options.get("CP8_R8_RESTORE")=="bound" else "spread_twin"
    pair=getattr(k,"_r8_sample",None) if spread else None
    if pair is not None and pair[3]!=sf.data_ptr():
        pair=None
    if pair is not None:
        keys,scales=pair[:2]
        step_k=(width-16384)//4096
        restore=r8.library(spread_lib,"r8_restore",4,2)
        r8.hits.append("direct_sample")
    elif spread:
        step_k=(width-16384)//4096
        keys,scales=torch.empty_like(k),torch.empty_like(sf)
        move=r8.library(spread_lib,"r8_spread",4,2)
        restore=r8.library(spread_lib,"r8_restore",4,2)
        rc=move(k.data_ptr(),sf.data_ptr(),keys.data_ptr(),scales.data_ptr(),
                width,step_k,stream.cuda_stream)
        if rc:
            raise RuntimeError(("R8 key rearrange",rc))
        r8.hits.append("spread")
    mapped=(r8.options.get("CP8_R8_FINISH")=="1" and len(bands)==1 and stream==other
            and slots.dtype in (torch.int32,torch.int64) and slots.device==q.device
            and slots.is_contiguous() and all(v.dtype==torch.int32 and v.shape==(offset,512)
            and v.device==q.device and v.stride(1)==1 and 512<=v.stride(0)<2**31//offset
            for v in (raw,pages) if v is not None))
    if mapped:
        finish=r8.library("finish4" if bins else "finish","r8_finish",8,5)
        base.library("publish","r7_publish",4,4)

    def issue(fn, v, ids, used, out, status, cap):
        if other!=stream:
            other.wait_stream(stream)
        args=(v.data_ptr(),ids.data_ptr(),used.data_ptr(),out.data_ptr(),status.data_ptr())
        if mapped:
            rc=finish(*args,slots.data_ptr(),pages.data_ptr(),raw.data_ptr() if raw is not None else None,
                      len(out),cap,slots.element_size(),pages.stride(0),
                      raw.stride(0) if raw is not None else 0,other.cuda_stream)
            r8.hits.append("finish")
        else:
            if spread:
                out.fill_(-1)
            rc=fn(*args,len(out),cap,other.cuda_stream)
            if spread and not rc:
                rc=restore(out.data_ptr(),ks.data_ptr(),ke.data_ptr(),status.data_ptr(),
                           len(out),step_k,other.cuda_stream)
                r8.hits.append(spread_lib)
        if rc:
            raise RuntimeError(("R8 exact selection",rc))
        # This event also protects device memory allocated by the producer stream.
        done = None
        if other!=stream:
            done = other.record_event()
            for tensor in (v,ids,used,out,status):
                tensor.record_stream(other)
        return out,status,done

    for a,b in bands:
        sl = slice(a,b)
        if exact_mid:
            split,order = cp8_r5.plans.get((b-a,width,width),(16,0))
        elif joined:
            split,order = (int(r8.options["CP8_R8_JOIN"]),int(width==262144))
        else:
            split,order = (8,0) if tail else cp8_r5.plans[(b-a,width,width)]
        inputs = q[sl],k,sf,weights[sl],ks[sl],ke[sl]
        lens=lengths[sl]
        body=r8.options.get("CP8_R8_BODY")
        interior=spread and ((width>65536 and body=="1") or (width>131072 and body=="long"))
        filt = screen(inputs[3],tail,compact,lens,rank,interior)
        first = 8192 if width==32768 else 16384
        cap = width//4 if width==32768 else width//8
        if rank:
            first=4096
            cap=max(8192,width//16) if sample!="safe" else cap
            if sample=="tight":
                cap=max(4096,width//32)
        buffers=None
        if r8.options.get("CP8_R8_ARENA")=="1" and len(bands)==1 and stream==other:
            buffers=(base.empty("prefix8",(b-a,first),q.device,torch.float32),
                     base.empty("values8",(b-a,cap),q.device,torch.float32),
                     base.empty("ids8",(b-a,cap),q.device,torch.int32))
        if r8.options.get("CP8_R8_SCORE")=="guard_w":
            lens=None
        screen_inputs=(inputs[0],keys,scales,*inputs[3:]) if spread else inputs
        out,status,event = cp8_compact.select(*screen_inputs,base.prefix_score,filt,split,order,
                              first,cap,selector=selector,lengths=lens,repair=m19,
                              defer=issue,buffers=buffers)
        queue.append((sl,inputs,out,status,event))
        if pair is not None:
            status[:1].bitwise_or_(pair[2])
    if other!=stream:
        stream.wait_event(queue[-1][-1])
    if r8.options.get("CP8_R8_DELAY") in ("both","extra"):
        from cp8_r8_prefetch import join
        join()
    send=None
    if (r8.options.get("CP8_R8_HANDOFF")=="1" and joined and not mapped
            and not unbanded and len(queue)==1 and stream==other
            and slots.dtype in (torch.int32,torch.int64) and slots.device==q.device
            and slots.is_contiguous() and out.dtype==torch.int32 and out.is_contiguous()
            and not (q.data_ptr() | out.data_ptr())%16
            and all(x.shape==out.shape and x.dtype==torch.int32 and x.device==q.device
                    and x.stride(1)==1 and 512<=x.stride(0)<2**31//len(q)
                    for x in (pages,raw) if x is not None)):
        handoff=r8.library("handoff","r8_handoff",15,6)
        pub=base.library("publish","r7_publish",4,4)
        size=8*(8328+4*(width+512))
        work=torch.empty(size,dtype=torch.uint8,device=q.device)
        args=(*[x.data_ptr() for x in (*inputs,status,out,work)],
              base.prefix_score,m19,pub,slots.data_ptr(),pages.data_ptr(),
              raw.data_ptr() if raw is not None else None,len(q),width,slots.element_size(),
              pages.stride(0),raw.stride(0) if raw is not None else 0,size,stream.cuda_stream)
        def send(scratch=work):
            rc=handoff(*args)
            if rc<0:
                raise RuntimeError(("R8 handoff",rc))
            if rc>8:
                return False
            r8.hits.append("native_handoff")
            base.hits.append("publish_hip")
            if rc:
                r8.hits.extend(("fused_repair","repair_"+str(rc)))
            return True

    def finish():
        submitted=send is not None and send()
        info=([[0,0]] if submitted else [queue[0][3][:2].tolist()] if len(queue)==1 else
              torch.stack([status[:2] for _,_,_,status,_ in queue]).tolist())
        if any(code and not (code==8 and 0<count<=32) for code,count in info):
            if cp8_fusion.audit:
                print("R8_REJECT",width,info,flush=True)
            r8.hits.append("batch_fallback")
            return False
        for (sl,inputs,out,status,_),(code,count) in zip(queue,info):
            if code:
                subset=status[2:2+count]
                if (unbanded and r8.options.get("CP8_R8_SUBSET")=="1" and out.is_contiguous()
                        and not (q.data_ptr() | out.data_ptr()) % 16):
                    import cp8_r8_subset
                    cp8_r8_subset.repair(inputs,subset,out,native,base.prefix_score)
                elif unbanded:
                    qr,wr,low,high=[x.index_select(0,subset) for x in
                                    (inputs[0],inputs[3],inputs[4],inputs[5])]
                    dense=torch.empty((count,width),device=q.device,dtype=torch.float32)
                    rc=base.prefix_score(*[x.data_ptr() for x in (qr,k,sf,wr,low,high,dense)],
                                         count,width,width,1,1,stream.cuda_stream)
                    if rc:
                        raise RuntimeError(("single band repair",rc))
                    fixed=torch.empty((count,512),device=q.device,dtype=torch.int32)
                    native(dense,high,out_offsets=low,out_indices=fixed)
                    out.index_copy_(0,subset.long(),fixed)
                else:
                    if (r8.options.get("CP8_R8_REPAIR")=="1" and out.is_contiguous()
                            and (inputs[0].data_ptr() | out.data_ptr()) % 16==0):
                        repair=r8.library("repair","r8_repair",11,4)
                        size=count*(8328+(width+512)*4)
                        tmp=torch.empty(size,dtype=torch.uint8,device=q.device)
                        rc=repair(*[x.data_ptr() for x in (*inputs,subset,out,tmp)],
                                  base.prefix_score,m19,len(out),width,count,size,stream.cuda_stream)
                        if rc:
                            raise RuntimeError(("R8 original-order repair",rc))
                        r8.hits.append("fused_repair")
                    else:
                        cp8_compact.repair_rows(inputs,subset,out,base.prefix_score,m19)
                r8.hits.append(("repair_" if rank else "ties_")+str(count))
            dst = pages[sl]
            logical = raw[sl] if raw is not None else None
            if not submitted and (code or not mapped) and not base.publish_hip(out,slots,dst,logical):
                return False
            if cp8_fusion.audit:
                ref = torch.empty_like(dst)
                raw_ref = torch.empty_like(logical) if logical is not None else None
                if medium:
                    from r14_attention_m13_live import select
                    m=len(out)
                    dense=torch.empty((m,width),device=q.device,dtype=torch.float32)
                    split,order=cp8_r5.plans.get((m,width,width),(16,0))
                    rc=base.prefix_score(*[x.data_ptr() for x in (*inputs,dense)],
                                         m,width,width,split,order,stream.cuda_stream)
                    if rc:
                        raise RuntimeError(("medium score",rc))
                    chosen=torch.empty_like(out)
                    if unbanded:
                        native(dense,lengths[sl],out_offsets=inputs[4],out_indices=chosen)
                    else:
                        select(native,dense,lengths[sl],inputs[4],chosen,False)
                    post(dense,chosen,inputs[4],slots,ref,raw_ref,False)
                    ok=torch.equal(chosen.sort(1).values,out.sort(1).values)
                elif joined:
                    ok=True
                    for lo,hi in reference_bands:
                        sub=slice(lo,hi)
                        ok &= base.publish(q[sub],kv,weights[sub],ks[sub],ke[sub],lengths[sub],width,
                                           slots,ref[sub],raw_ref[sub] if raw_ref is not None else None,
                                           native,post)
                else:
                    ok = base.publish(inputs[0],kv,inputs[3],inputs[4],inputs[5],lengths[sl],width,
                                      slots,ref,raw_ref,native,post)
                if not ok or not torch.equal(ref,dst) or (raw_ref is not None and
                                                           not torch.equal(logical,raw_ref)):
                    raise ValueError(("R8 band publication",sl))
            r8.hits.append("medium_band" if medium else "joined_band" if joined else mode+"_band")
        return True

    if (r8.options.get("CP8_R8_POSTPONE")=="1" and rank and spread and not mapped
            and len(queue)==1 and stream==other and pages.shape==(offset,512)
            and (raw is None or raw.shape==pages.shape)):
        from cp8_r8_publication import postpone
        def complete():
            if finish():
                return
            # No second CP prefetch or state mutation on a rejected compact row.
            # Reconstruct the same dense logits in the original band sequence.
            from r14_attention_m13_live import select
            for lo,hi in reference_bands:
                sl=slice(lo,hi)
                m=hi-lo
                split,order=cp8_r5.plans.get((m,width,width),(8 if tail and not medium else 16,0))
                dense=torch.empty((m,width),device=q.device,dtype=torch.float32)
                src=q[sl],k,sf,weights[sl],ks[sl],ke[sl],dense
                rc=base.prefix_score(*[x.data_ptr() for x in src],m,width,width,
                                     split,order,stream.cuda_stream)
                if rc:
                    raise RuntimeError(("R8 deferred dense",rc))
                chosen=torch.empty((m,512),device=q.device,dtype=torch.int32)
                if unbanded:
                    native(dense,lengths[sl],out_offsets=ks[sl],out_indices=chosen)
                else:
                    select(native,dense,lengths[sl],ks[sl],chosen,False)
                post(dense,chosen,ks[sl],slots,pages[sl],raw[sl] if raw is not None else None,False)
            r8.hits.append("postpone_dense")
        if postpone(stream,complete):
            return True
    return finish()

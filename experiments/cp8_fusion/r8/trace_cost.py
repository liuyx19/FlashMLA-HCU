"""Report rank-zero HIP launch timelines and collective payloads from untimed traces."""
import csv
import json
import statistics
import sys
from pathlib import Path


def union(ops):
    total=last=0
    for op in sorted(ops,key=lambda r:r["ts"]):
        end=op["ts"]+op["dur"]
        total+=max(0,end-max(last,op["ts"]))
        last=max(last,end)
    return total


def capture(p):
    events=[x for x in json.loads(p.read_bytes())["traceEvents"] if x.get("ph")=="X"]
    if p.parent.name.startswith("rank"):
        region,=[e for e in events if e.get("name")=="r8_measured" and e.get("cat")=="user_annotation"]
        lo,hi=region["ts"],region["ts"]+region["dur"]
        events=[x for x in events if lo<=x["ts"]<=hi]
    return events


def trace(p):
    events=capture(p)
    ops=[x for x in events if x.get("cat") in {"kernel","gpu_memcpy","gpu_memset"}]
    assert ops
    runtime=[x for x in events if x.get("cat")=="cuda_runtime"]
    launches={x["args"]["correlation"]:x for x in runtime
              if "Launch" in x["name"] and "Kernel" in x["name"] and "correlation" in x["args"]}
    cpu=[x["dur"] for x in launches.values()]
    queue=[]
    other=[]
    comm=[]
    coll=[]
    kinds={"bfloat16":2,"half":2,"float":4,"int":4,"byte":1,"long":8,"char":1}
    label=p.name.split(".")[0]
    for op in ops:
        arg=op.get("args",{})
        host=launches.get(arg.get("correlation"))
        if host:
            queue.append(op["ts"]-host["ts"]-host["dur"])
        if not any(tag in op["name"].lower() for tag in ("nccl","rccl")):
            other.append(op)
            continue
        comm.append(op)
        width=kinds.get(arg.get("dtype","").lower())
        def size(side):
            n=arg.get(side+" msg nelems")
            return n*width if width and isinstance(n,int) else None
        coll.append(dict(case=label,kernel=op["name"],us=round(op["dur"],3),
                         stream=arg.get("stream"),dtype=arg.get("dtype"),
                         in_bytes=size("In"),out_bytes=size("Out"),group=arg.get("Group size")))
    start=min(x["ts"] for x in ops)
    stop=max(x["ts"]+x["dur"] for x in ops)
    def host_duration(fragment):
        return sum(x["dur"] for x in runtime if fragment in x["name"])
    def med(v):
        return statistics.median(v) if v else None
    active=union(ops)
    dtoh=[x for x in ops if x["cat"]=="gpu_memcpy" and "DtoH" in x["name"]]
    transfers={x["args"].get("correlation"):x for x in runtime if "Memcpy" in x["name"]}
    waiting=[]
    for x in dtoh:
        host=transfers.get(x["args"].get("correlation"))
        if host:
            waiting.append(max(0,min(host["dur"],x["ts"]-host["ts"])))
    result=dict(case=label,count=len(ops),span=stop-start,gaps=stop-start-active,
                comm=union(comm),other=union(other),overlap=union(comm)+union(other)-active,
                launch_calls=len(cpu),launch_host=sum(cpu),launch_median=med(cpu),
                correlated=len(queue),start_minus_return_median=med(queue),
                host_wait_event=host_duration("WaitEvent"),host_stream_sync=host_duration("StreamSynchronize"),
                host_copy=host_duration("Memcpy"),host_device_sync_with_probe=host_duration("DeviceSynchronize"),
                dtoh_count=len(dtoh),dtoh_bytes=sum(x["args"].get("bytes",0) for x in dtoh),
                dtoh_device=union(dtoh),dtoh_matched=len(waiting),dtoh_before_transfer=sum(waiting),
                copies_bytes=sum(x.get("args",{}).get("bytes",0) for x in ops if x["cat"]=="gpu_memcpy"))
    return {k:round(v,3) if isinstance(v,float) else v for k,v in result.items()},coll


if __name__=="__main__":
    folder=Path("../replay-results")/("fusion-"+sys.argv[1])
    summary,events=[],[]
    for p in sorted(folder.glob("*.trace.json")):
        row,coll=trace(p)
        summary.append(row)
        events.extend(coll)
    for records,key in [(summary,"cost"),(events,"collectives")]:
        assert records
        with open(f"docs/results/cp8-r8-{sys.argv[2]}-{key}.csv","w",newline="") as f:
            w=csv.DictWriter(f,records[0],lineterminator="\n")
            w.writeheader()
            w.writerows(records)

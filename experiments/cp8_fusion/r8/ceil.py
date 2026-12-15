"""Machine-local MMAC/copy references and HIP residency estimates for extracted objects."""
import statistics
import csv
import ctypes as ct
from pathlib import Path
import torch
from smoke import function,invoke

lib="build/libr8_ceil.so"
fn=function(lib,"measure_roof",2,2)
occ=ct.CDLL(lib).active_blocks
occ.argtypes=[ct.c_char_p,ct.c_char_p,ct.c_int,ct.c_int]
occ.restype=ct.c_int
prop=torch.cuda.get_device_properties(0)
print("DEVICE",prop)
cu=prop.multi_processor_count
max_threads=prop.max_threads_per_multi_processor
assert prop.warp_size==64
size=512*1024*1024
src=torch.randint(-128,128,(size,),device="cuda",dtype=torch.int8)
dst=torch.empty_like(src)
for kind,label in enumerate(("int8","bf16","copy")):
    blocks=cu*32 if kind<2 else size//32768
    samples=[]
    for i in range(41):
        a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        a.record()
        invoke(fn,[src,dst],[blocks,kind])
        b.record()
        b.synchronize()
        if i>=10:
            samples.append(a.elapsed_time(b))
    ms=statistics.median(samples)
    if kind<2:
        k=32>>kind
        expected=4096*8*k
        assert torch.all(dst.view(torch.int32)[:blocks*256]==expected)
        ops=blocks*4*8*4096*2*16*16*k
    else:
        assert torch.equal(dst,src)
        ops=2*size
    print("CEIL",label,cu,max_threads,ops,ms,min(samples),ops/ms/1e9,ops/min(samples)/1e9)

for suffix in ("joint","staged","weights"):
    for r in csv.DictReader(open("docs/results/cp8-r8-isa-"+suffix+".csv")):
        sym=r["symbol"]
        if not any(part in sym for part in ("persistent","prefix_bound","select512","tail_mm")):
            continue
        if "tail_mm" in sym and "Lb1ELb1E" not in sym:
            continue
        threads=256
        if "tail_mm" in sym:
            import re
            waves=int(re.findall(r"Li(\d+)E",sym)[2])
            threads=waves*64
        path=Path("build/r7-isa")/(r["lib"]+".hsaco")
        count=occ(bytes(path),sym.encode(),threads,0)
        print("OCC",r["lib"],sym,threads,count,max_threads,round(threads*count/max_threads,5))
        assert count>=1

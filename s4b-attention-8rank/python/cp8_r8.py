"""R8 opt-in experiments. All changes are disabled on the control path."""
import os
import ctypes
import hashlib
from functools import lru_cache

options = {k: v for k, v in os.environ.items() if k.startswith("CP8_R8_")}
active = False
hits = []
hashes = {}


@lru_cache(None)
def library(name, symbol, ptrs, ints):
    import cp8_r7
    if name in ("joint","tail") and options.get("CP8_R8_PROJECTIONS")=="v2":
        name+="_v2"
    path = cp8_r7.build / f"libr8_{name}.so"
    hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    fn = getattr(ctypes.CDLL(str(path)), symbol)
    fn.argtypes = [ctypes.c_void_p]*ptrs + [ctypes.c_int]*ints + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def install():
    if options.get("CP8_R8_FAST"):
        import cp8_query,cp8_r2
        cp8_query.large_fast=fast
        cp8_r2.large_fast=fast
    if options.get("CP8_R8_STRIPE"):
        import cp8_query
        cp8_query.stripe=striped
    if options.get("CP8_R8_BANDS_MODE"):
        import cp8_r7
        import cp8_r8_bands
        cp8_r7.batch_publish = cp8_r8_bands.publish
        if options.get("CP8_R8_BANDS"):
            import cp8_r3
            cp8_r3.wrap(cp8_r7,"batch_publish","r8_bands")


def fast(stage):
    if active and options["CP8_R8_FAST"] in (stage,"both"):
        hits.append("cached_"+stage)
        return True
    return False


def striped(args):
    if not active:
        return False
    import cp8_query
    import cp8_r6
    import torch
    a,b,sa,sb,z,p,f,t=args[:8]
    if torch.cuda.is_current_stream_capturing() or not 3072<=t<=4096:
        return False
    first=((t+255)//256)*128
    for lo,hi in ((0,first),(first,t)):
        r=slice(lo,hi)
        n=hi-lo
        cp8_r6.fast(cp8_query.expand,(((n+127)//128)*128,),
                    (a[r],b,sa[r],sb,z[r],p[r],f,n,128,256,64,True,2,2),
                    7,num_warps=8,num_stages=2)
    hits.append("stripe_q")
    return True


def bind(layer):
    if options.get("CP8_R8_META")=="1":
        import cp8_r8_metadata
        cp8_r8_metadata.install()
    if options.get("CP8_R8_AHEAD"):
        import cp8_r8_prep
        cp8_r8_prep.install(layer)
    if options.get("CP8_R8_SPARSE"):
        import cp8_r8_sparse
        cp8_r8_sparse.install()
    if options.get("CP8_R8_BCAST"):
        import cp8_r8_comm
        cp8_r8_comm.install()
    if options.get("CP8_R8_RMS"):
        import cp8_r8_rms
        cp8_r8_rms.install(type(layer))
    if options.get("CP8_R8_INDEX"):
        import cp8_r8_index
        cp8_r8_index.install(layer)
    if options.get("CP8_R8_NORM_CHECK"):
        import cp8_r8_trace
        cp8_r8_trace.norm_check(type(layer))
    if options.get("CP8_R8_QA") or options.get("CP8_R8_OB"):
        import cp8_r8_proj
        cp8_r8_proj.install(layer)
    if options.get("CP8_R8_Q"):
        import cp8_r8_q
        cp8_r8_q.install(type(layer))


def begin(label):
    global active, hits
    active = label == "r8"
    hits = []


def metadata():
    return dict(r8_options=options, r8_libraries=hashes)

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
    path = cp8_r7.build / f"libr8_{name}.so"
    hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    fn = getattr(ctypes.CDLL(str(path)), symbol)
    fn.argtypes = [ctypes.c_void_p]*ptrs + [ctypes.c_int]*ints + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def install():
    if options.get("CP8_R8_BANDS_MODE"):
        import cp8_r7
        import cp8_r8_bands
        cp8_r7.batch_publish = cp8_r8_bands.publish


def bind(layer):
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

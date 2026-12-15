"""R8 opt-in experiments. All changes are disabled on the control path."""
import os

options = {k: v for k, v in os.environ.items() if k.startswith("CP8_R8_")}
active = False
hits = []
hashes = {}


def install():
    if options.get("CP8_R8_BANDS_MODE"):
        import cp8_r7
        import cp8_r8_bands
        cp8_r7.batch_publish = cp8_r8_bands.publish


def bind(layer):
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

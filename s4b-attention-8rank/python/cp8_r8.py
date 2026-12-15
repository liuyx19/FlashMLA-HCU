"""R8 opt-in experiments. All changes are disabled on the control path."""
import os

options = {k: v for k, v in os.environ.items() if k.startswith("CP8_R8_")}
active = False
hits = []


def install():
    pass


def begin(label):
    global active, hits
    active = label == "r8"
    hits = []


def metadata():
    return dict(r8_options=options)

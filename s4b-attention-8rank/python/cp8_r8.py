"""R8 opt-in experiments. All changes are disabled on the control path."""
import os

options = {k: v for k, v in os.environ.items() if k.startswith("CP8_R8_")}
active = False
hits = []


def install():
    if options.get("CP8_R8_Q"):
        from sglang.srt.models.deepseek_v4 import MQALayer
        import cp8_r8_q
        cp8_r8_q.install(MQALayer)


def begin(label):
    global active, hits
    active = label == "r8"
    hits = []


def metadata():
    return dict(r8_options=options)

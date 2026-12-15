"""Run host-only ordering checks on the publication hooks in an isolated process."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as Obj
from contextvars import ContextVar
from unittest.mock import patch


def check(directory):
    actions = []
    stream = object()
    call = ContextVar("source", default=None)
    r8 = Obj(active=True, hits=[])
    a6 = Obj(finish=lambda *args, **kwargs: actions.append("remap"))
    torch = Obj(cuda=Obj(current_stream=lambda device: stream))
    spec = importlib.util.spec_from_file_location(
        "publication", directory / "cp8_r8_publication.py")
    pub = importlib.util.module_from_spec(spec)
    token = Obj(device=0)

    class Layer:
        layer_id = 2
        compress_ratio = 2
        indexer = True

        def forward(self, branch):
            batch = Obj(seq_lens_cpu=[131072])
            if branch == "multi":
                batch.seq_lens_cpu.append(32)
            pool = Obj(_a6_pending=Obj(history=Obj(layer=self.layer_id), ratio=2))
            backend = Backend()
            backend.token_to_kv_pool = pool
            call.set([self, batch, pool])
            ok = pub.postpone(stream, lambda: actions.append("publish"))
            if branch == "multi":
                assert not ok
                return
            assert ok
            if branch == "exception":
                raise ValueError("interrupted")
            if branch == "early":
                return
            if branch == "twice":
                pub.postpone(stream, lambda: None)
            if branch != "skip":
                a6.finish(pool, batch, self.layer_id, token)
                if branch == "duplicate":
                    a6.finish(pool, batch, self.layer_id, token)
            assert not actions
            if branch == "new_batch":
                batch = Obj(seq_lens_cpu=[131072])
            if branch == "new_pool":
                backend.token_to_kv_pool = Obj()
            if branch == "changed":
                pool._a6_pending = None
            if branch == "new_stream":
                torch.cuda.current_stream = lambda _: object()
            return backend._forward_attention(token, token, token, self, batch, 2)

    class Backend:
        def _forward_attention(self, *args):
            actions.append("attention")
            return True

    stubs = dict(torch=torch, a6_live_gate=a6, cp8_r8=r8, cp8_r8_prefetch=Obj(call=call))
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(pub)
        pub.install(Layer, Backend)
        layer = Layer()
        assert not pub.postpone(stream, lambda: None)
        layer.forward("multi")
        for bad in ("exception", "early", "twice", "duplicate", "skip",
                    "new_batch", "new_pool", "changed", "new_stream"):
            try:
                layer.forward(bad)
            except (RuntimeError, ValueError) as exc:
                assert isinstance(exc, ValueError) == (bad == "exception")
            else:
                raise AssertionError(bad)
            assert not actions and pub._pending.get() is None and pub._owner.get() is None
            torch.cuda.current_stream = lambda _: stream
            assert layer.forward("valid") and actions == ["publish", "remap", "attention"]
            actions.clear()
        a6.finish(None, None, None, token)
        assert actions == ["remap"]
    print("publication scope, fallback and 9 invalid/valid sequences passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Validation requires assertions")
    check(Path(sys.argv[1] if len(sys.argv) > 1 else "s4b-attention-8rank/python"))

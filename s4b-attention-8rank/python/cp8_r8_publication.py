"""Bound the CP8 selection lifetime to one source-layer forward."""
from contextvars import ContextVar
from functools import wraps

import torch
import cp8_r8 as r8


_owner = ContextVar("r8_full_owner", default=None)
_pending = ContextVar("r8_full_publication", default=None)


def postpone(stream, finish):
    from cp8_r8_prefetch import call
    state = call.get()
    if state is None or _owner.get() is not state[0] or state[2] is None:
        return False
    layer, batch, pool = state
    transfer = getattr(pool, "_a6_pending", None)
    if (transfer is None or transfer.ratio != 2 or transfer.history.layer != layer.layer_id
            or layer.compress_ratio != 2 or len(batch.seq_lens_cpu) != 1):
        return False
    if _pending.get() is not None:
        raise RuntimeError("overlapping index publications")
    _pending.set((layer.layer_id, batch, pool, transfer, stream, finish, None))
    r8.hits.append("postpone")
    return True


def install(cls, impl):
    import a6_live_gate as a6
    run = cls.forward
    forward = impl._forward_attention
    remap = a6.finish

    @wraps(run)
    def scoped(self, *args, **kwargs):
        if not r8.active or self.compress_ratio != 2 or self.indexer is None:
            return run(self, *args, **kwargs)
        owner = _owner.set(self)
        token = _pending.set(None)
        try:
            result = run(self, *args, **kwargs)
            if _pending.get() is not None:
                raise RuntimeError("unused source-layer selection")
            return result
        finally:
            _pending.reset(token)
            _owner.reset(owner)

    @wraps(remap)
    def after_publish(pool, batch, layer, indices, **kwargs):
        task = _pending.get()
        if task is None:
            return remap(pool, batch, layer, indices, **kwargs)
        owner, req, source, transfer, stream, finish, action = task
        if (layer != owner or batch is not req or pool is not source or action is not None
                or pool._a6_pending is not transfer or torch.cuda.current_stream(indices.device) != stream):
            raise RuntimeError("extra mapping owner changed")

        def apply():
            remap(pool, batch, layer, indices, **kwargs)
            r8.hits.append("postpone_remap")

        _pending.set((*task[:-1], apply))

    @wraps(forward)
    def consume(self, q, k, v, layer, forward_batch, compress_ratio, *args, **kwargs):
        task = _pending.get()
        if task is not None:
            owner, req, pool, transfer, stream, finish, action = task
            if (not r8.active or layer.layer_id != owner or forward_batch is not req
                    or compress_ratio != 2 or torch.cuda.current_stream(q.device) != stream
                    or action is None or self.token_to_kv_pool is not pool
                    or pool._a6_pending is not transfer):
                raise RuntimeError("index publication owner changed")
            _pending.set(None)
            finish()
            action()
            r8.hits.append("postpone_consume")
        return forward(self, q, k, v, layer, forward_batch, compress_ratio, *args, **kwargs)

    cls.forward = scoped
    impl._forward_attention = consume
    a6.finish = after_publish

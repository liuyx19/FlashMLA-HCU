"""Check the public API against a dense reference on synthetic inputs."""

import unittest

import torch

from flashmla_hcu import SparsePrefill


def reference(q, kv, indices, scale, sink, lengths):
    ids = indices[:, 0].long()
    valid = (ids >= 0) & (ids < kv.shape[0])
    if lengths is not None:
        valid &= torch.arange(ids.shape[1])[None, :] < lengths[:, None]
    gathered = kv[:, 0][ids.masked_fill(~valid, 0)].double()
    logits = (q.double() @ gathered.transpose(1, 2)) * scale
    logits = logits.masked_fill(~valid[:, None, :], float("-inf"))
    maximum = logits.amax(dim=-1)
    lse = logits.logsumexp(dim=-1)
    normalizer = torch.logaddexp(lse, sink.double()) if sink is not None else lse
    normalizer = normalizer.masked_fill(normalizer == float("-inf"), float("inf"))
    output = (logits - normalizer[..., None]).exp() @ gathered
    return output.float(), maximum.float(), lse.masked_fill(lse == -torch.inf, torch.inf).float()


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "needs a gfx936 HIP GPU")
class SparsePrefillTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        if not getattr(props, "gcnArchName", "").startswith("gfx936"):
            raise unittest.SkipTest("needs gfx936")
        cls.prefill = SparsePrefill()

    def check_shape(self, topk, kv_rows, use_sink, use_lengths):
        rng = torch.Generator().manual_seed(15686)
        q = torch.randn(3, 64, 512, generator=rng).to(torch.bfloat16)
        kv = torch.randn(kv_rows, 1, 512, generator=rng).to(torch.bfloat16)
        ids = torch.randint(kv_rows, (3, 1, topk), generator=rng, dtype=torch.int32)
        ids[0, 0, :3] = torch.tensor([-1, kv_rows, -7])
        ids[2, 0] = -1
        sink = torch.linspace(-0.75, 0.75, 64) if use_sink else None
        lengths = torch.tensor([topk, topk - 7, 0], dtype=torch.int32) if use_lengths else None
        scale = 512**-0.5

        expected = reference(q, kv, ids, scale, sink, lengths)
        output = self.prefill(
            q.cuda(), kv.cuda(), ids.cuda(), scale=scale,
            sink=sink.cuda() if sink is not None else None,
            lengths=lengths.cuda() if lengths is not None else None,
        )
        for result, target, (rtol, atol) in zip(
            output, expected, ((0.03, 0.015), (0.0002, 0.0002), (0.0002, 0.0002)),
            strict=True,
        ):
            torch.testing.assert_close(result.cpu().float(), target, rtol=rtol, atol=atol)

    def test_swa_without_optional_inputs(self):
        self.check_shape(128, 256, use_sink=False, use_lengths=False)

    def test_swa_with_sink_and_lengths(self):
        self.check_shape(128, 256, use_sink=True, use_lengths=True)

    def test_csa_short_history(self):
        self.check_shape(640, 1024, use_sink=True, use_lengths=True)

    def test_csa_long_history(self):
        self.check_shape(640, 65537, use_sink=True, use_lengths=True)


if __name__ == "__main__":
    unittest.main()

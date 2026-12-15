"""Do not let padded queries read a positional SWA index outside their window."""
import torch
import triton
import triton.language as tl
import cp8_r8


@triton.jit
def _copy(indices, real, out, W: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, 256) + 256 * tl.program_id(1)
    x = tl.load(indices + i * W + j, (i < tl.load(real)) & (j < W), other=-1)
    tl.store(out + i * W + j, x, j < W)


def masked_indices(cache, indices):
    if not cp8_r8.active or cache.num_reqs != 1:
        return indices
    real = getattr(cache, "real_query_seq_lens", None)
    if (real is None or real.shape != (1,) or real.dtype != torch.int32 or
            indices.ndim != 2 or not indices.is_contiguous() or
            indices.device != real.device or indices.dtype != torch.int32 or
            indices.size(0) != cache.num_qo_tokens or not indices.numel()):
        return indices
    n, w = indices.shape
    out = torch.empty_like(indices)
    _copy[(n, triton.cdiv(w, 256))](indices, real, out, w)
    cp8_r8.hits.append("mask_padding")
    return out

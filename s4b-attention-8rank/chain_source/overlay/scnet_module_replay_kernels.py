"""HCU prototype preserving BF16 rounding between the two projections."""

import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def requant_wo_a(raw, input_scale, weight_scale, quantized, output_scale, formula: tl.constexpr = 3, GROUP_ROWS: tl.constexpr = 0):
    row = tl.program_id(0)
    column = tl.arange(0, 8192)
    group = column // 1024
    offset = row * 8192 + column
    if GROUP_ROWS:
        offset = (group * GROUP_ROWS + row) * 1024 + column % 1024
    accum = tl.load(raw + offset).to(tl.float32)
    src_scale = tl.load(input_scale + row * 8 + group)
    channel_scale = tl.load(weight_scale + column)
    if formula == 1:
        product = accum * (src_scale * channel_scale)
    else:
        product = (accum * src_scale) * channel_scale
    bf16 = product.to(tl.bfloat16)
    value = bf16.to(tl.float32)
    absolute_max = tl.maximum(tl.max(tl.abs(value)), 1e-10)
    if formula == 2:
        converted = libdevice.round(value / (absolute_max / 127))
    elif formula == 3:
        converted = libdevice.nearbyint(value * (127 / absolute_max))
    else:
        converted = libdevice.round(value * (127 / absolute_max))
    tl.store(quantized + row * 8192 + column, converted.to(tl.int8))
    tl.store(output_scale + row, absolute_max / 127)

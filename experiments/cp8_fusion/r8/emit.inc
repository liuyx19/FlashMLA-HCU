// SPDX-License-Identifier: Apache-2.0
// A lane owns two sets of four scores from the same row. Reserve once in
// the compact output, preserving absolute column IDs for the final selector.
static_assert(NTiles == 2 && Tile32x128::KHalfN == 64);
#ifdef R8_PULL
const float bound = limits[mu];
#else
const float bound = compact.limit[row];
#endif
const int left = tile_n + n_block + lane / 16;
unsigned errors = 0;
auto mark = [&](auto full) {
    unsigned mask = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float value = c_out[mu][j / 4][j % 4];
        const int col = left + (j / 4) * 64 + (j % 4) * 4;
        const bool valid = decltype(full)::value ||
                             (col >= start && col < end && col < num_k_tokens);
        errors |= unsigned(valid && !isfinite(value));
        mask |= unsigned(valid && value >= bound) << j;
    }
    return mask;
};
const bool full =
#ifdef R8_PREFIX_CTA
    Interior ||
#endif
    (start <= tile_n && end >= tile_n + 128 && num_k_tokens >= tile_n + 128);
const unsigned mask = full ? mark(std::true_type{}) : mark(std::false_type{});
if (mask) {
    const int count = __builtin_popcount(mask);
    int base = atomicAdd(compact.counts + row, count);
    if (base + count > compact.capacity) {
        errors |= 2;
    } else {
#ifdef R8_BITS
        // Each lane usually has zero or one live position. Keep all eight
        // source values in named registers so indexing needs no local array.
        for (unsigned bits=mask;bits;bits&=bits-1) {
            const unsigned j=__builtin_ctz(bits);
            const floatx4 a=c_out[mu][0], b=c_out[mu][1];
            const float v0=(j&1)?a[1]:a[0], v1=(j&1)?a[3]:a[2];
            const float v2=(j&1)?b[1]:b[0], v3=(j&1)?b[3]:b[2];
            const float value=(j&4)?((j&2)?v3:v2):((j&2)?v1:v0);
            const int at=row*compact.capacity+base++;
            out[at]=value;
            compact.ids[at]=left+(j>>2)*64+(j&3)*4;
        }
#else
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (mask & (1u << j)) {
                const int at = row * compact.capacity + base++;
#ifdef R8_AOS
                reinterpret_cast<int2*>(out)[at]=make_int2(
                    __float_as_int(c_out[mu][j / 4][j % 4]),left+(j / 4)*64+(j % 4)*4);
#else
                out[at] = c_out[mu][j / 4][j % 4];
                compact.ids[at] = left + (j / 4) * 64 + (j % 4) * 4;
#endif
            }
        }
#endif
    }
}
if (errors) atomicOr(compact.invalid, errors);

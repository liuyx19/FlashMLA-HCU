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
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (mask & (1u << j)) {
                const int at = row * compact.capacity + base++;
                out[at] = c_out[mu][j / 4][j % 4];
                compact.ids[at] = left + (j / 4) * 64 + (j % 4) * 4;
            }
        }
    }
}
if (errors) atomicOr(compact.invalid, errors);

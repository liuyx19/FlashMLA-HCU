// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.


#include <hip/hip_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <string>
#include <type_traits>

#include "utils.h"

// R7 builds are separate DSOs. The bundled reference retains its original ABI.
#ifndef R7_HEAD_PAIR
#define R7_HEAD_PAIR 0
#endif
#ifdef R7_TRIPLE
constexpr int QStages = 3;
#else
constexpr int QStages = R7_HEAD_PAIR ? 4 : 2;
#endif

namespace lightop::fp4_mqa {
namespace {

using detail::bf16_t;
using detail::floatx4;
using detail::uint32x4_t;
namespace wrap = detail::even_wrap;

// Reuse the lane's row offset across heads; only the scalar head offset changes.
// Invalid lanes retain the OOB sentinel even as the head advances.
__device__ __forceinline__ void issue_w_head_soffset(
    float& dst, const uint32x4_t& rsrc, int row_offset, int head) {
#ifdef R8_W
    const int head_offset = head * 32 * static_cast<int>(sizeof(float));
#else
    const int head_offset = head * static_cast<int>(sizeof(float));
#endif
    asm volatile("buffer_load_dword %0, %1, %2, %3 offen"
                 : "=&v"(dst)
                 : "v"(row_offset), "s"(rsrc), "s"(head_offset)
                 : "memory");
}

struct Tile32x128 {
    static constexpr int M = 32;
#ifdef R8_WIDE
    static constexpr int N = 256;
    static constexpr int KHalfN = 128;
#else
    static constexpr int N = 128;
    static constexpr int KHalfN = 64;
#endif
    static constexpr int K = 128;
    static constexpr int PanelK = 64;
    static constexpr int Waves = 4;
    static constexpr int NTilesPerWave = 2;
    static constexpr int MTilesPerWave = 2;
    static constexpr int QSplits = 16;      // Upper bound on Q shards per K tile.
    // Use the fewest Q shards (a power of two) that still launch this many
    // CTAs per CU: each extra shard decodes the K tile again. This balances
    // K reuse for long sequences against parallel work for short sequences.
    static constexpr int TargetCtasPerCU = 48;
};

static_assert(wrap::is_supported_v<bf16_t, Tile32x128::M, Tile32x128::K,
                                   Tile32x128::PanelK, Tile32x128::Waves>);

// K-only LDS layout. A 16B slot holds 8 BF16 values. Rotating the three
// K-slot bits puts the two 16B chunks loaded by adjacent lanes in distinct
// bank quartets; the row-slot parity supplies the other bit needed by the
// MMAC B-read lane groups. All operations are integer coordinate transforms:
// no lane shuffle or data permutation is required.
__device__ __forceinline__ int k_lds_elem_index(int row, int col, int panel) {
    const int row_block = row >> 5;
    const int within = row & 31;
    const int wrap_id = within & 3;
    const int row_slot = within >> 2;
    const int k_slot = col >> 3;
    const int rotated_k = ((k_slot & 3) << 1) | (k_slot >> 2);
    const int bank_slot = (wrap_id << 1) ^ (row_slot & 1) ^ rotated_k ^
                          (panel << 2);
    return (row_block * 4 + wrap_id) * 512 +
           (row_slot * 8 + bank_slot) * 8 + (col & 7);
}

__device__ __forceinline__ uint16_t round_bf16(float x) {
    const uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return (bits >> 16) | 0x40u;
    return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}

// Same E2M1/UE8M0 bit semantics as paged_mqa_logits_fp4::decode_fp4.
__device__ __forceinline__ uint16_t decode_fp4_bf16(unsigned code, unsigned scale) {
    const unsigned mag = code & 7u;
    const unsigned sign = (code & 8u) << 12;
    const unsigned base = mag >= 2 ? 0x3f00u + (mag << 6)
                                   : (mag == 1 ? 0x3f00u : 0u);
    const int exponent = static_cast<int>(base >> 7) + static_cast<int>(scale) - 127;
    if (scale < 255 && (mag == 0 || (exponent > 0 && exponent < 255)))
        return sign | (mag == 0 ? 0u : (static_cast<unsigned>(exponent) << 7)
                                      | (base & 0x7fu));
    const float factor = scale == 255 ? INFINITY
                                      : ldexpf(1.0f, static_cast<int>(scale) - 127);
    return round_bf16(__uint_as_float((sign | base) << 16) * factor);
}

// One 16-byte packed load covers exactly one 32-value MXFP4 scale group.
// Each output is 8 adjacent BF16 values, so it can be written as one LDS b128.
__device__ __forceinline__ void decode_group32(
    const uint32x4_t& packed, unsigned scale, uint32x4_t (&out)[4]) {
#if defined(__gfx936__) || defined(__gfx938__)
    // Every nonzero E2M1 magnitude stays normal BF16 for scales [2,252].
    // Build the scaled magnitude table once per group; leave magnitude zero
    // zero and restore signs after lookup, including the sign of negative zero.
    if (scale >= 2 && scale <= 252) {
        const int delta = (static_cast<int>(scale) - 127) * 128;
        const uint32_t delta_pair = static_cast<uint32_t>(delta) * 0x10001u;
        const uint32_t p0 = 0x3f000000u + (static_cast<uint32_t>(delta) << 16);
        const uint32_t p1 = 0x3fc03f80u + delta_pair;
        const uint32_t p2 = 0x40404000u + delta_pair;
        const uint32_t p3 = 0x40c04080u + delta_pair;
        // v_perm selectors 0..3 address src1 bytes, 4..7 address src0 bytes.
        // Each byte plane is an eight-entry table in two VGPRs.
        const uint32_t lo0 = __builtin_amdgcn_perm(p1, p0, 0x06040200u);
        const uint32_t lo1 = __builtin_amdgcn_perm(p3, p2, 0x06040200u);
        const uint32_t hi0 = __builtin_amdgcn_perm(p1, p0, 0x07050301u);
        const uint32_t hi1 = __builtin_amdgcn_perm(p3, p2, 0x07050301u);
#pragma unroll
        for (int group8 = 0; group8 < 4; ++group8) {
            const uint32_t w = packed[group8];
            // Mask off signs: selectors 8..15 are special v_perm modes.
            const uint32_t sel_even = w & 0x07070707u;
            const uint32_t sel_odd = (w >> 4) & 0x07070707u;
            const uint32_t even_lo = __builtin_amdgcn_perm(lo1, lo0, sel_even);
            const uint32_t odd_lo = __builtin_amdgcn_perm(lo1, lo0, sel_odd);
            const uint32_t even_hi = __builtin_amdgcn_perm(hi1, hi0, sel_even)
                                     | ((w << 4) & 0x80808080u);
            const uint32_t odd_hi = __builtin_amdgcn_perm(hi1, hi0, sel_odd)
                                    | (w & 0x80808080u);
            const uint32_t lo01 = __builtin_amdgcn_perm(odd_lo, even_lo, 0x05010400u);
            const uint32_t lo23 = __builtin_amdgcn_perm(odd_lo, even_lo, 0x07030602u);
            const uint32_t hi01 = __builtin_amdgcn_perm(odd_hi, even_hi, 0x05010400u);
            const uint32_t hi23 = __builtin_amdgcn_perm(odd_hi, even_hi, 0x07030602u);
            out[group8] = {
                __builtin_amdgcn_perm(hi01, lo01, 0x05010400u),
                __builtin_amdgcn_perm(hi01, lo01, 0x07030602u),
                __builtin_amdgcn_perm(hi23, lo23, 0x05010400u),
                __builtin_amdgcn_perm(hi23, lo23, 0x07030602u),
            };
        }
        return;
    }
#endif
    // Preserve the original subnormal, overflow and UE8M0=255/NaN behavior.
#pragma unroll
    for (int group8 = 0; group8 < 4; ++group8) {
        uint32x4_t decoded = {0, 0, 0, 0};
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int byte_index = group8 * 4 + pair;
            const unsigned byte = (packed[byte_index / 4] >> ((byte_index % 4) * 8)) & 255u;
            const unsigned lo = decode_fp4_bf16(byte & 15u, scale);
            const unsigned hi = decode_fp4_bf16(byte >> 4, scale);
            decoded[pair] = lo | (hi << 16);
        }
        out[group8] = decoded;
    }
}

// Four neighboring lanes load the four 16B chunks of one K row. Every group
// of eight lanes therefore loads two adjacent 64B rows, i.e. a full 128B
// aligned interval across one buffer_load_dwordx4 instruction's lanes.
// This is an address-layout property; cache/DRAM transactions are hardware
// dependent. Each 64-row half of the N tile
// stores both decoded 64-D panels in 16 KiB LDS. B fragments are copied to
// VGPRs before the next half overwrites LDS.
template <bool NTail>
__device__ __forceinline__ void stage_k_half_tile(
    bf16_t (&k_lds)[2][Tile32x128::KHalfN * Tile32x128::PanelK],
    const int32_t* k_scale,
    int tile_n, int num_k_tokens, const uint32x4_t& k_rsrc) {
    const int wave = threadIdx.x / 64;
    const int lane = threadIdx.x % 64;
    const int chunk = lane & 3;
    const int local_n = wave * 16 + (lane >> 2);
    const int abs_n = tile_n + local_n;
    const bool valid = !NTail || abs_n < num_k_tokens;
    const int packed_offset = valid ? abs_n * 64 + chunk * 16 : -1;
    uint32x4_t raw;
    detail::buffer_load_dwordx4_vgpr(raw, k_rsrc, packed_offset);
    const uint32_t sf = valid ? static_cast<uint32_t>(k_scale[abs_n]) : 0x7f7f7f7fu;
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");

    const int panel = chunk >> 1;
    const unsigned scale = (sf >> (chunk * 8)) & 255u;
    uint32x4_t decoded[4];
    decode_group32(raw, scale, decoded);
#pragma unroll
    for (int group8 = 0; group8 < 4; ++group8) {
        const int local_k = (chunk & 1) * 32 + group8 * 8;
        const int lds_index = k_lds_elem_index(local_n, local_k, panel);
        *reinterpret_cast<uint32x4_t*>(k_lds[panel] + lds_index) = decoded[group8];
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

using uint32x2_t = uint32_t __attribute__((ext_vector_type(2)));

// C and D are distinct operands. Passing a loop-invariant zero C to each
// head's first MMAC lets the zero VGPR quartet be initialized before the H
// loop, while every later MMAC consumes the previous D. The BF16 even-wrap
// operand layout uses the unmodified instruction on both gfx936 and gfx938.
__device__ __forceinline__ floatx4 mmac_bf16_inline(
    const uint32_t a01[2], const uint32_t b01[2], floatx4 c) {
#if defined(__gfx936__) || defined(__gfx938__)
    const uint32x2_t a = {a01[0], a01[1]};
    const uint32x2_t b = {b01[0], b01[1]};
    floatx4 d;
    asm volatile("v_mmac_f32_16x16x16_bf16 %0, %1, %2, %3"
                 : "=&v"(d) : "v"(a), "v"(b), "v"(c));
    return d;
#else
    // Lightop also builds code objects for other architectures. The host
    // dispatch rejects those devices before launching this kernel.
    return c;
#endif
}

// Preserve the original K32 fragment order. Changing the channels in each
// MMAC changes intermediate FP32 overflow, even when all Q/K values are finite.
__device__ __forceinline__ uint32x4_t ds_read_q_step(
    bf16_t q_stage[][Tile32x128::M * Tile32x128::PanelK], int mu, int t) {
    const int lane = threadIdx.x % 64;
    const int index = wrap::lds_elem_index_from_mk<bf16_t, Tile32x128::M, Tile32x128::K,
                                                   Tile32x128::PanelK, Tile32x128::Waves>(
        mu * 16 + lane % 16, (t & 1) * 32 + (lane / 16) * 8);
    return *reinterpret_cast<const uint32x4_t*>(q_stage[t >> 1] + index);
}

// Keep four independent M16xN16 accumulators in flight. For each step pair,
// issue the first BF16 MMAC for every dot before its dependent second MMAC.
// Independent dots cover MMAC latency while retaining the even-wrap Q stage. `after_first_frag` runs once the first
// fragment's MMACs are issued, so independent VALU work (the previous head's
// epilogue) is not stuck behind this head's MMAC results.
template <typename AfterFirstFrag>
__device__ __forceinline__ void bf16_mmac_head_interleaved(
    bf16_t q_lds[][Tile32x128::M * Tile32x128::PanelK],
    const uint32x4_t* b_reg, floatx4 (&dot)[2][2],
    floatx4 zero_c, const uint32x4_t (&first_a)[2], AfterFirstFrag&& after_first_frag) {
    uint32x4_t a_reg[2][2];
    a_reg[0][0] = first_a[0];
    a_reg[0][1] = first_a[1];
#pragma unroll
    for (int frag = 1; frag < 4; ++frag) {
        const int stage = frag & 1;
#pragma unroll
        for (int mu = 0; mu < 2; ++mu) a_reg[stage][mu] = ds_read_q_step(q_lds, mu, frag);
        const int previous = stage ^ 1;
        const int previous_frag = frag - 1;
#ifndef R8_NO_PRIO
        asm volatile("s_setprio 1" ::: "memory");
#endif
#pragma unroll
        for (int half = 0; half < 2; ++half) {
#pragma unroll
            for (int nu = 0; nu < 2; ++nu) {
                const uint32x4_t bv = b_reg[previous_frag * 2 + nu];
                const uint32_t b01[2] = {bv[2 * half], bv[2 * half + 1]};
#pragma unroll
                for (int mu = 0; mu < 2; ++mu) {
                    const uint32x4_t av = a_reg[previous][mu];
                    const uint32_t a01[2] = {av[2 * half], av[2 * half + 1]};
                    if (previous_frag == 0 && half == 0)
                        dot[mu][nu] = mmac_bf16_inline(a01, b01, zero_c);
                    else
                        dot[mu][nu] = mmac_bf16_inline(a01, b01, dot[mu][nu]);
                }
            }
        }
#ifndef R8_NO_PRIO
        asm volatile("s_setprio 0" ::: "memory");
#endif
#if defined(R8_LATE)
        if (frag == 2) after_first_frag();
#else
        if (frag == 1) after_first_frag();
#endif
    }

#ifndef R8_NO_PRIO
    asm volatile("s_setprio 1" ::: "memory");
#endif
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
        for (int nu = 0; nu < 2; ++nu) {
            const uint32x4_t bv = b_reg[3 * 2 + nu];
            const uint32_t b01[2] = {bv[2 * half], bv[2 * half + 1]};
#pragma unroll
            for (int mu = 0; mu < 2; ++mu) {
                const uint32x4_t av = a_reg[1][mu];
                const uint32_t a01[2] = {av[2 * half], av[2 * half + 1]};
                dot[mu][nu] = mmac_bf16_inline(a01, b01, dot[mu][nu]);
            }
        }
    }
#ifndef R8_NO_PRIO
    asm volatile("s_setprio 0" ::: "memory");
#endif
}

// Paired epilogue: expose eight independent activation instructions before
// consuming either packet in the weighted sum. The two FP32 lanes share W.
__device__ __forceinline__ void accum_relu_paired(
    floatx4 (&sum)[2][2], const floatx4 (&dot)[2][2], float w0, float w1) {
    const float weights[2] = {w0, w1};
#pragma unroll
    for (int mu = 0; mu < 2; ++mu) {
        const detail::floatx2 weight = {weights[mu], weights[mu]};
#pragma unroll
        for (int nu = 0; nu < 2; nu += 2) {
            floatx4 activated0, activated1;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                activated0[j] = detail::relu0_f32(dot[mu][nu][j]);
                activated1[j] = detail::relu0_f32(dot[mu][nu + 1][j]);
            }
            floatx4 s0 = sum[mu][nu];
            floatx4 s1 = sum[mu][nu + 1];
            s0.xy = activated0.xy * weight + s0.xy;
            s0.zw = activated0.zw * weight + s0.zw;
            s1.xy = activated1.xy * weight + s1.xy;
            s1.zw = activated1.zw * weight + s1.zw;
            sum[mu][nu] = s0;
            sum[mu][nu + 1] = s1;
        }
    }
}

#ifdef R8_STAGE
#include "stagger.inc"
#endif

// One head of the Q tile via DirectToLDS, in the same even-wrap layout as
// detail::issue_q_head, with every head-independent part computed once: the
// buffer resource, per-lane row/column offsets and the wave-uniform M0 LDS
// targets. Lane L fills the natural 16B chunk L%8 of its panel row.
// The head offset goes into soffset; rows past the M tail keep
// voffset -1, which stays out of bounds for every head, as in
// issue_w_head_soffset.
struct QHeadIssuer {
    using Traits = wrap::Traits<bf16_t, Tile32x128::M, Tile32x128::K,
                                Tile32x128::PanelK, Tile32x128::Waves>;
    static_assert(Traits::kAccessCnt == 1, "one DirectToLDS access per wave and panel");
    static constexpr int Panels = Tile32x128::K / Tile32x128::PanelK;
    uint32x4_t rsrc;
    int voff[Panels];
    int m0[QStages][Panels];  // [stage][panel]

    template <bool RowGuard>
    __device__ __forceinline__ void init(
        const bf16_t* q_tile, int stride_q, int valid_rows,
        bf16_t (&q_lds)[QStages][Panels][Tile32x128::M * Tile32x128::PanelK]) {
        // With one access per wave, the issue index is the wave index.
        const int wave = __builtin_amdgcn_readfirstlane((threadIdx.x / 64) & 3);
        const int lane = threadIdx.x % 64;
        const int wrap_id = wave % Traits::kNumWraps;
        const int row = (wave / Traits::kNumWraps) * Traits::kMBlock + wrap_id + (lane / 8) * 4;
        rsrc = detail::make_buffer_rsrc(q_tile);
#pragma unroll
        for (int panel = 0; panel < Panels; ++panel) {
            const int col = (lane % 8) * Traits::kElemsPerAccess +
                            panel * Tile32x128::PanelK;
#if defined(R8_Q) && R8_Q == 2
            const int index = panel * 2048 + threadIdx.x * 8;
#elif defined(R8_Q)
            const int index = row * 128 + col;
#else
            const int index = row * stride_q + col;
#endif
            voff[panel] = RowGuard && row >= valid_rows ? -1 : index * Traits::kElemBytes;
#pragma unroll
            for (int stage = 0; stage < QStages; ++stage)
                m0[stage][panel] = __builtin_amdgcn_readfirstlane(
                    static_cast<int>(reinterpret_cast<uintptr_t>(q_lds[stage][panel])) +
                    wave * Traits::kElemsPerWarpAccess * Traits::kElemBytes
#ifndef R7_LINEAR_LDS
                    + ((wrap_id * 2) << 16)
#endif
                    );
        }
    }

    __device__ __forceinline__ void issue(int stage, int head) const {
#ifdef R8_Q
        const int head_offset = head * 32 * Tile32x128::K * Traits::kElemBytes;
#else
        const int head_offset = head * Tile32x128::K * Traits::kElemBytes;
#endif
#ifdef R8_WIDE
        // Each group of four waves owns one K64 panel of a shared Q tile.
        const int panel = __builtin_amdgcn_readfirstlane(threadIdx.x / 256);
        asm volatile(
            "s_mov_b32 m0, %1\n\t"
            "buffer_load_dwordx4 %0, %2, %3 offen offset:0 lds"
            :: "v"(panel ? voff[1] : voff[0]), "s"(panel ? m0[stage][1] : m0[stage][0]),
               "s"(rsrc), "s"(head_offset) : "memory");
#else
#pragma unroll
        for (int panel = 0; panel < Panels; ++panel)
            asm volatile(
                "s_mov_b32 m0, %1\n\t"
                "buffer_load_dwordx4 %0, %2, %3 offen offset:0 lds"
                :: "v"(voff[panel]), "s"(m0[stage][panel]), "s"(rsrc), "s"(head_offset)
                : "memory");
#endif
    }
};

#ifdef R7_COMPACT
struct Compact {
    const float *limit;
    int *ids;
    int *counts;
    int *invalid;
    int capacity;
    int prefix;
};
#endif

#ifndef R8_WAVES
#define R8_WAVES 1
#endif
#ifdef R8_PREFIX_CTA
template <bool MTail, bool NTail, bool Interior=false>
#else
template <bool MTail, bool NTail>
#endif
__global__ __launch_bounds__(Tile32x128::N * 2, R8_WAVES) void bf16_fp4_persistent128_q16_kernel(
    const bf16_t* __restrict__ q, const uint8_t* __restrict__ k_payload,
    const int32_t* __restrict__ k_scale, const float* __restrict__ weights,
    const int32_t* __restrict__ ks, const int32_t* __restrict__ ke,
    float* __restrict__ out, int num_q_tokens, int num_k_tokens,
    int num_heads, int out_width, int q_splits, bool contiguous, int group_k
#ifdef R7_COMPACT
    , Compact compact
#endif
    ) {
#if defined(__gfx936__) || defined(__gfx938__)
    constexpr int BM = Tile32x128::M;
    constexpr int BN = Tile32x128::N;
    constexpr int BK = Tile32x128::K;
    constexpr int WK = Tile32x128::PanelK;
    constexpr int Waves = Tile32x128::Waves;
    constexpr int MTiles = Tile32x128::MTilesPerWave;
    constexpr int NTiles = Tile32x128::NTilesPerWave;
#if R7_HEAD_PAIR || defined(R7_STATIC) || defined(R7_TRIPLE)
    num_heads = 32; // dg_hist_score always passes 32.
#endif

    // K staging ends before Q staging starts: both K halves are already in
    // b_reg, and the final K-read wait/barrier protects this LDS handoff.
    // Overlay the 16 KiB K panels with the 16 KiB double-buffered Q stages.
    // The two Q stages remain disjoint for next-head DirectToLDS prefetch.
    union alignas(1024) SharedLds {
        bf16_t k[2][Tile32x128::KHalfN * WK];
        bf16_t q[QStages][2][BM * WK];
    };
    static_assert(sizeof(SharedLds) == std::max(QStages * BM,Tile32x128::KHalfN) * 2 * WK * sizeof(bf16_t));
    __shared__ SharedLds shared_lds;
    auto& k_lds = shared_lds.k;
    auto& q_lds = shared_lds.q;
    int skip = 0;
#ifdef R7_COMPACT
    skip = compact.prefix;
#endif
    const int k_tiles = (num_k_tokens - skip + BN - 1) / BN;
    const int group = group_k ? group_k : k_tiles;
    const int first_k = blockIdx.x / (group * q_splits) * group;
    const int valid_k = min(group, k_tiles - first_k);
    const int slot = blockIdx.x - first_k * q_splits;
    const int tile_n = skip + (first_k + slot % valid_k) * BN;
    const int q_shard = slot / valid_k;
    const int wave = threadIdx.x / 64;
    const int lane = threadIdx.x % 64;
    const int n_block = wave * 16;

    uint32x4_t b_reg[(BK / 32) * NTiles];
    const uint32x4_t k_rsrc = detail::make_buffer_rsrc(k_payload);
    const detail::PackC4Plan pack_plan = detail::precompute_pack_c_contig4(lane);

    // Retain all decoded K fragments in VGPRs across the assigned Q tiles.
    bool k_ready = false;
    // Each wave checks the same 32 row predicates, so skip/load decisions
    // agree across the CTA. Keep EXEC complete whenever a WG barrier runs.
    
    int count = (num_q_tokens+BM-1)/BM;
    int first=contiguous ? count*q_shard/q_splits : q_shard;
    int last=contiguous ? count*(q_shard+1)/q_splits : count;
    for(int tile_m=first*BM; tile_m<last*BM; tile_m+=(contiguous?1:q_splits)*BM) {
        // Every wave votes on the same 32 Q rows before staging this K tile.
#ifdef R8_PREFIX_CTA
        if constexpr (!Interior)
#endif
        {
        const int probe_row = tile_m + (lane & 31);
        const bool overlap = probe_row < num_q_tokens &&
            tile_n < ke[probe_row] && tile_n + BN > ks[probe_row];
        if (__ballot(overlap) == 0) continue;
        }

        // Do not decode K for CTAs whose assigned Q tiles are all masked.
        if (!k_ready) {
#pragma unroll
            for (int half = 0; half < BN / Tile32x128::KHalfN; ++half) {
                stage_k_half_tile<NTail>(k_lds, k_scale,
                                         tile_n + half * Tile32x128::KHalfN,
                                         num_k_tokens, k_rsrc);
                // Match ds_read_q_step and the legacy K32 partial sums.
#pragma unroll
                for (int t = 0; t < BK / 32; ++t) {
                    const int panel = t >> 1;
#pragma unroll
                    for (int nu = 0; nu < NTiles / 2; ++nu) {
                        const int row = n_block + nu * 16 + (lane & 15);
                        const int col = (t & 1) * 32 + (lane >> 4) * 8;
                        const int lds_index = k_lds_elem_index(row, col, panel);
                        b_reg[t * NTiles + half * (NTiles / 2) + nu] =
                            *reinterpret_cast<const uint32x4_t*>(k_lds[panel] + lds_index);
                    }
                }
                asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
            }

            k_ready = true;
        }
        const int w_addr0 = (lane & 15) * 4;
        const int w_addr1 = ((lane & 15) + 16) * 4;
        floatx4 zero_c = {0.f, 0.f, 0.f, 0.f};
        // Keep one physical zero quartet live across all heads.
        asm volatile("" : "+v"(zero_c));

        const int valid_m = MTail ? min(BM, num_q_tokens - tile_m) : BM;
#ifdef R8_PULL
        float limits[2];
        int starts[2],ends[2];
#pragma unroll
        for(int mu=0;mu<2;++mu) {
            int row=tile_m+16*mu+(lane&15);
            if constexpr (MTail) row=min(row,num_q_tokens-1);
            limits[mu]=compact.limit[row];
#if R8_PULL == 2
#ifdef R8_PREFIX_CTA
            if constexpr(!Interior)
#endif
            {
                starts[mu]=ks[row];
                ends[mu]=ke[row];
                asm volatile("" : "+v"(starts[mu]), "+v"(ends[mu]));
            }
#endif
            asm volatile("" : "+v"(limits[mu]));
        }
#endif

        floatx4 c_out[MTiles][NTiles];
#pragma unroll
        for (int mu = 0; mu < MTiles; ++mu)
#pragma unroll
            for (int nu = 0; nu < NTiles; ++nu)
                c_out[mu][nu] = {0.f, 0.f, 0.f, 0.f};

        const uint32x4_t w_rsrc = detail::make_buffer_rsrc(
            weights + static_cast<size_t>(tile_m) * num_heads);
        const int w_row_offset = detail::weight_voff_lane<BM, MTail>(
#ifdef R8_W
            lane, 1, 0, valid_m);
#else
            lane, num_heads, 0, valid_m);
#endif
#if defined(R8_WAVE)
        // Input order [Mt,H,K32,M16,K8,row,8]. Waves issue their own Q
        // reads without per-head inter-wave dependencies or LDS writes.
        auto load = [&](uint32x4_t (&reg)[8], int h) {
            auto ptr = reinterpret_cast<const uint32x4_t*>(q) +
                       (tile_m*32*128)/8 + h*512 + lane;
#pragma unroll
            for (int i=0;i<8;++i) reg[i]=ptr[i*64];
        };
        uint32x4_t reg[8];
        load(reg,0);
        const float *row_weight=weights+tile_m*32+(lane&15);
        float wa=row_weight[0],wb=row_weight[16];
        floatx4 prev[2][2]={};
        float wp0=0,wp1=0;
#pragma unroll 1
        for (int h=0;h<32;++h) {
            uint32x4_t next[8];
            float w0=wa, w1=wb;
            if (h<31) {
                load(next,h+1);
                wa=row_weight[(h+1)*32];
                wb=row_weight[(h+1)*32+16];
            }
            floatx4 dot[2][2];
#pragma unroll
            for (int f=0;f<4;f++) {
#pragma unroll
                for (int half=0;half<2;half++) {
#pragma unroll
                    for (int n=0;n<2;n++) {
                        auto bv=b_reg[f*2+n];
                        uint32_t b[2]={bv[2*half],bv[2*half+1]};
#pragma unroll
                        for (int r=0;r<2;r++) {
                            auto av=reg[2*f+r];
                            uint32_t a[2]={av[2*half],av[2*half+1]};
                            dot[r][n]=mmac_bf16_inline(a,b,(f|half)?dot[r][n]:zero_c);
                        }
                    }
                }
                if (f==0) accum_relu_paired(c_out,prev,wp0,wp1);
            }
            wp0=w0;
            wp1=w1;
#pragma unroll
            for (int i=0;i<4;i++) prev[i/2][i%2]=dot[i/2][i%2];
            if (h<31) {
#pragma unroll
                for (int i=0;i<8;++i) reg[i]=next[i];
            }
        }
        accum_relu_paired(c_out,prev,wp0,wp1);
#else
        // Prime head 0 before the loop. After each head's weight is unpacked,
        // issue the next head's Q and W before the current head's MMAC. The LDS
        // stages are disjoint; wait for current Q reads and pending VMEM writes
        // before the barrier that makes the next stage visible to every wave.
        QHeadIssuer q_issuer;
        q_issuer.init<MTail>(q + static_cast<size_t>(tile_m) * num_heads * BK,
                             num_heads * BK, valid_m, q_lds);
        q_issuer.issue(0, 0);
#ifdef R8_W2
        const auto *pairs=reinterpret_cast<const detail::floatx2*>(weights+tile_m*32);
        detail::floatx2 w_raw=pairs[lane&15];
        asm volatile("s_waitcnt vmcnt(0)" : "+v"(w_raw) :: "memory");
#else
        float w_raw;
#if R7_HEAD_PAIR
        q_issuer.issue(1, 1);
        float w_second;
        issue_w_head_soffset(w_second, w_rsrc, w_row_offset, 1);
#endif
        issue_w_head_soffset(w_raw, w_rsrc, w_row_offset, 0);
        detail::wait_vmcnt0_dep(w_raw);
#endif
        asm volatile("s_barrier" ::: "memory");
#ifdef R7_TRIPLE
        q_issuer.issue(1, 1);
        float ahead;
        issue_w_head_soffset(ahead, w_rsrc, w_row_offset, 1);
#endif

        // Each head's epilogue is deferred into the next head's MMACs. The
        // first deferred epilogue adds relu(0)*0 = +0 to the +0-initialized
        // sums, which leaves them bitwise unchanged; heads still accumulate in
        // ascending order. Reuse one deferred accumulator set to limit
        // register liveness; actual allocation depends on the compiler.
        floatx4 c_prev[MTiles][NTiles];
#pragma unroll
        for (int mu = 0; mu < MTiles; ++mu)
#pragma unroll
            for (int nu = 0; nu < NTiles; ++nu)
                c_prev[mu][nu] = {0.f, 0.f, 0.f, 0.f};
        float w_prev0 = 0.f, w_prev1 = 0.f;

        // Q remains BF16 throughout the head loop and MMAC schedule.
        auto compute_head = [&](auto prefetch_tag, int head, int stage) {
            constexpr bool prefetch = decltype(prefetch_tag)::value;
            float w0, w1;
#ifdef R8_W2
            w0=w_raw[0];
            w1=w_raw[1];
#else
            // Independent gathers for the two M16 rows.
            w0 = __int_as_float(__builtin_amdgcn_ds_bpermute(
                w_addr0, __float_as_int(w_raw)));
            w1 = __int_as_float(__builtin_amdgcn_ds_bpermute(
                w_addr1, __float_as_int(w_raw)));
#endif
            // Issue current-head DS reads before preparing the next head.
            uint32x4_t first_a[2];
#pragma unroll
            for (int mu = 0; mu < 2; ++mu)
                first_a[mu] = ds_read_q_step(q_lds[stage], mu, 0);
            __builtin_amdgcn_sched_barrier(0);
#ifdef R8_W2
            detail::floatx2 next_w_raw;
            if constexpr (prefetch) {
                q_issuer.issue(stage ^ 1, head + 1);
                next_w_raw=pairs[(head+1)*16+(lane&15)];
            }
#else
            float next_w_raw;
            if constexpr (prefetch) {
                q_issuer.issue(stage ^ 1, head + 1);
                issue_w_head_soffset(next_w_raw, w_rsrc, w_row_offset, head + 1);
            }
#endif
            floatx4 c_head[MTiles][NTiles];
#ifdef R8_NOW
            bf16_mmac_head_interleaved(q_lds[stage], b_reg, c_head, zero_c, first_a, [] {});
            accum_relu_paired(c_out, c_head, w0, w1);
#else
#ifdef R8_STAGE
            staged_dot(q_lds[stage],b_reg,c_head,zero_c,first_a,c_out,c_prev,w_prev0,w_prev1);
#else
            bf16_mmac_head_interleaved(q_lds[stage], b_reg, c_head, zero_c, first_a,
                                       [&] { accum_relu_paired(c_out, c_prev, w_prev0, w_prev1); });
#endif
#pragma unroll
            for (int mu = 0; mu < MTiles; ++mu)
#pragma unroll
                for (int nu = 0; nu < NTiles; ++nu)
                    c_prev[mu][nu] = c_head[mu][nu];
            w_prev0 = w0;
            w_prev1 = w1;
#endif
            if constexpr (prefetch) {
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#ifdef R8_W2
                asm volatile("s_waitcnt vmcnt(0)" : "+v"(next_w_raw) :: "memory");
#else
                detail::wait_vmcnt0_dep(next_w_raw);
#endif
                asm volatile("s_barrier" ::: "memory");
                w_raw = next_w_raw;
            }
        };
#ifdef R7_TRIPLE
        // One stage consumed, one pending and one newly issued. Each group
        // contains two direct-to-LDS loads and one VGPR weight load.
        auto triple = [&](auto stage, int head) {
            constexpr int cur = decltype(stage)::value;
            constexpr int nxt = (cur + 2) % 3;
            q_issuer.issue(nxt, head+2);
            float future;
            issue_w_head_soffset(future, w_rsrc, w_row_offset, head+2);
            compute_head(std::false_type{},head,cur);
            asm volatile("s_waitcnt lgkmcnt(0) vmcnt(%2)\n\ts_barrier"
                         : "+v"(ahead) : "v"(future), "n"(R7_TRIPLE) : "memory");
            w_raw=ahead;
            ahead=future;
        };
#pragma unroll 1
        for (int head=0;head<30;head+=3) {
            triple(std::integral_constant<int,0>{},head);
            triple(std::integral_constant<int,1>{},head+1);
            triple(std::integral_constant<int,2>{},head+2);
        }
        compute_head(std::false_type{},30,0);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        detail::wait_vmcnt0_dep(ahead);
        asm volatile("s_barrier" ::: "memory");
        w_raw=ahead;
        compute_head(std::false_type{},31,1);
#elif R7_HEAD_PAIR
        // Keep the two current panels intact while both waves of prefetch run.
        // No partial vmcnt assumption is needed at the pair boundary.
        auto pair = [&](auto base, int head, auto more) {
            constexpr int cur = decltype(base)::value;
            constexpr int nxt = cur ^ 2;
            float a, b;
            if constexpr (decltype(more)::value) {
                q_issuer.issue(nxt, head+2);
                issue_w_head_soffset(a, w_rsrc, w_row_offset, head+2);
            }
            compute_head(std::false_type{}, head, cur);
            w_raw = w_second;
            if constexpr (decltype(more)::value) {
                q_issuer.issue(nxt+1, head+3);
                issue_w_head_soffset(b, w_rsrc, w_row_offset, head+3);
            }
            compute_head(std::false_type{}, head+1, cur+1);
            if constexpr (decltype(more)::value) {
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                detail::wait_vmcnt0_dep(b);
                asm volatile("s_barrier" ::: "memory");
                w_raw = a;
                w_second = b;
            }
        };
        using Low = std::integral_constant<int,0>;
        using High = std::integral_constant<int,2>;
#pragma unroll 1
        for (int h=0; h<28; h+=4) {
            pair(Low{}, h, std::true_type{});
            pair(High{}, h+2, std::true_type{});
        }
        pair(Low{}, 28, std::true_type{});
        pair(High{}, 30, std::false_type{});
#else
        int head = 0;
#ifdef R7_STATIC
#pragma unroll 1
#endif
        for (; head + 2 < num_heads; head += 2) {
            compute_head(std::true_type{}, head, 0);
            compute_head(std::true_type{}, head + 1, 1);
        }
        if (head + 1 < num_heads)
            compute_head(std::true_type{}, head, 0);
        compute_head(std::false_type{}, num_heads - 1, (num_heads - 1) & 1);
#endif
#ifndef R8_NOW
        accum_relu_paired(c_out, c_prev, w_prev0, w_prev1);
#endif
#endif

        // The output has local columns, but K staging used absolute K tiles so
        // all 32 Q rows may safely share one K panel even when their ks differ.
        // The fill pass initializes every column that this kernel leaves unwritten.
#pragma unroll
        for (int mu = 0; mu < MTiles; ++mu) {
            const int row = tile_m + mu * 16 + (lane % 16);
            if (row >= num_q_tokens) continue;
#ifdef R8_EMIT_8
#if defined(R8_PULL) && R8_PULL == 2
#ifdef R8_PREFIX_CTA
            const int start = Interior ? 0 : starts[mu];
            const int end = Interior ? num_k_tokens : ends[mu];
#else
            const int start = starts[mu];
            const int end = ends[mu];
#endif
#else
#ifdef R8_PREFIX_CTA
            const int start = Interior ? 0 : ks[row];
            const int end = Interior ? num_k_tokens : ke[row];
#else
            const int start = ks[row];
            const int end = ke[row];
#endif
#endif
#include "emit.inc"
#else
            const int start = ks[row];
            const int end = ke[row];
#pragma unroll
            for (int nu = 0; nu < NTiles; ++nu) {
#if defined(R8_RAW) && defined(R7_COMPACT)
                // Four values of the same row, with a stride of four in N.
                const floatx4 scores = c_out[mu][nu];
                const int abs_col = tile_n + (nu / (NTiles / 2)) * Tile32x128::KHalfN +
                                    n_block + (nu % (NTiles / 2)) * 16 + lane / 16;
                constexpr int col_step = 4;
#else
                const floatx4 scores = detail::pack_c_contig4(c_out[mu][nu], pack_plan);
                const int abs_col = tile_n + (nu / (NTiles / 2)) * Tile32x128::KHalfN +
                                    n_block + (nu % (NTiles / 2)) * 16 + (lane / 16) * 4;
                const int local_col = abs_col - start;
                constexpr int col_step = 1;
#endif
#ifdef R7_COMPACT
                const float bound = compact.limit[row];
#ifdef R8_STATUS
                unsigned invalid=0;
#endif
#ifdef R8_PACK
                unsigned mask=0;
#endif
                #pragma unroll
                for (int j=0; j<4; ++j) {
                    const int col = abs_col+j*col_step;
                    if (col>=start && col<end && col<num_k_tokens) {
                        float value = scores[j];
#ifdef R8_STATUS
                        invalid |= !isfinite(value);
#else
                        if (!isfinite(value)) atomicOr(compact.invalid, 1);
#endif
#ifdef R8_PACK
                        mask |= unsigned(value>=bound)<<j;
#else
                        if (value >= bound) {
                            int i = atomicAdd(compact.counts+row, 1);
                            if (i<compact.capacity) {
                                int index = row*compact.capacity+i;
                                out[index] = value;
                                compact.ids[index] = col;
                            } else if (i == compact.capacity) {
                                atomicOr(compact.invalid, 2);
                            }
                        }
#endif
                    }
                }
#ifdef R8_STATUS
                if (invalid) atomicOr(compact.invalid,1);
#endif
#ifdef R8_PACK
                if (mask) {
                    int count=__builtin_popcount(mask);
                    int i=atomicAdd(compact.counts+row,count);
                    if (i+count>compact.capacity) {
                        atomicOr(compact.invalid,2);
                    } else {
                        #pragma unroll
                        for (int j=0;j<4;++j) {
                            if (mask&(1u<<j)) {
                                int index=row*compact.capacity+i++;
                                out[index]=scores[j];
                                compact.ids[index]=abs_col+j*col_step;
                            }
                        }
                    }
                }
#endif
#else
                if (abs_col >= start && abs_col + 3 < end && local_col + 3 < out_width &&
                    (local_col & 3) == 0) {
                    *reinterpret_cast<floatx4*>(out + static_cast<size_t>(row) * out_width +
                                                 local_col) = scores;
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = abs_col + j;
                        const int local = col - start;
                        if (col >= start && col < end && local >= 0 && local < out_width)
                            out[static_cast<size_t>(row) * out_width + local] = scores[j];
                    }
                }
#endif
            }
#endif
        }
        // The next Q tile can overwrite stage 0, regardless of
        // the last head's parity. Finish every wave's Q/epilogue DS reads.
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    }
#else
    // Even-wrap dwordx4 direct-to-LDS is also architecture-specific.
    // The host rejects unsupported devices; do not emit those instructions
    // into Lightop's gfx928 (or older) code objects.
    __builtin_trap();
#endif
}

// The dense kernel writes row r's local column j exactly when the absolute
// key ks[r]+j lies in [max(ks[r],0), min(ke[r], written_end)), where
// written_end is the end of the last K tile. Fill every other column with
// -inf so the output does not need a full -inf initialization.
__device__ __forceinline__ void fill_unwritten_logits_row(
    float* __restrict__ out, const int32_t* __restrict__ ks,
    const int32_t* __restrict__ ke, int out_width, int64_t written_end) {
    const int row = blockIdx.x;
    const int64_t start = ks[row];
    const int64_t end = ke[row] < written_end ? ke[row] : written_end;
    const int64_t head = -start;
    const int head_end = static_cast<int>(head < 0 ? 0 : head > out_width ? out_width : head);
    const int64_t tail = end - start;
    const int tail_begin = static_cast<int>(
        tail < head_end ? head_end : tail > out_width ? out_width : tail);
    float* dst = out + static_cast<int64_t>(row) * out_width;
    for (int64_t col = threadIdx.x; col < head_end; col += blockDim.x) dst[col] = -INFINITY;
    // out_width is 4-aligned, so every row starts 16-byte aligned.
    const int64_t aligned = (static_cast<int64_t>(tail_begin) + 3) & ~3LL;
    for (int64_t col = static_cast<int64_t>(tail_begin) + threadIdx.x; col < aligned && col < out_width; col += blockDim.x)
        dst[col] = -INFINITY;
    for (int64_t col = aligned + threadIdx.x * 4; col < out_width; col += blockDim.x * 4)
        *reinterpret_cast<floatx4*>(dst + col) = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
}

__global__ __launch_bounds__(256) void fill_unwritten_logits_kernel(
    float* __restrict__ out, const int32_t* __restrict__ ks,
    const int32_t* __restrict__ ke, int out_width, int64_t written_end) {
    fill_unwritten_logits_row(out, ks, ke, out_width, written_end);
}

} // anonymous namespace
#ifdef R7_COMPACT
#include "compact.inc"
#else
extern "C" __attribute__((visibility("default")))
int dg_hist_score(const void* q,const void* k,const void* sf,const void* w,const void* ks,const void* ke,
                  void* out,int rows,int keys,int width,int splits,int contiguous,void* raw_stream) {
    if(rows<1 || keys<1 || width%4 || splits<1 || splits>(rows+31)/32) return -1;
    auto stream=reinterpret_cast<hipStream_t>(raw_stream);
    constexpr int BN=Tile32x128::N;
    int tiles=(keys+BN-1)/BN;
    if((contiguous & 2) == 0)
        fill_unwritten_logits_kernel<<<rows,256,0,stream>>>((float*)out,(const int*)ks,(const int*)ke,width,(int64_t)tiles*BN);
    #define SCORE(M,N) bf16_fp4_persistent128_q16_kernel<M,N><<<tiles*splits,BN*2,0,stream>>>( \
        (const detail::bf16_t*)q,(const uint8_t*)k,(const int*)sf,(const float*)w, \
        (const int*)ks,(const int*)ke,(float*)out,rows,keys,32,width,splits,(contiguous&1)!=0,contiguous>>2)
    if(rows%32 && keys%BN){SCORE(true,true);}
    else if(rows%32){SCORE(true,false);}
    else if(keys%BN){SCORE(false,true);}
    else{SCORE(false,false);}
    return hipGetLastError();
}
#endif
} // namespace

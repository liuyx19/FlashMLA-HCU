// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

// Layout only for the dg_hist_score 32x128 Q tile. Wave w loads rows
// w+4*i. The rotated path adds 2*w 16-byte slots within a 1 KiB wave.
namespace lightop::fp4_mqa::detail::even_wrap {
using uint32x4_t = uint32_t __attribute__((ext_vector_type(4)));
template<class T, int M, int K, int P, int W>
constexpr bool is_supported_v = sizeof(T)==2 && M==32 && K==128 && P==64 && W==4;

template<class T, int M, int K, int P, int W>
struct Traits {
    static_assert(is_supported_v<T,M,K,P,W>);
    static constexpr int kAccessCnt=1, kNumWraps=4, kMBlock=32;
    static constexpr int kElemsPerAccess=8, kElemBytes=2, kElemsPerWarpAccess=512;
};

template<class T, int M, int K, int P, int W>
__device__ __forceinline__ int lds_elem_index_from_mk(int row, int col) {
    static_assert(is_supported_v<T,M,K,P,W>);
    const int wave=row&3;
#ifdef R7_ROTATE
    return wave*512 + (((row>>2)*64 + col + wave*16)&511);
#else
    return wave*512 + (row>>2)*64 + col;
#endif
}

// utils.h also declares a generic prefetch path. This build uses QHeadIssuer.
template<class T, int M, int K, int P, int W, bool Guard>
__device__ void prefetch_panel_to_lds(T*,T*,int,int,int,int) = delete;
}
#ifndef R7_ROTATE
#define R7_LINEAR_LDS 1
#endif

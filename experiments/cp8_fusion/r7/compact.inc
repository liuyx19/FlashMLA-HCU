// SPDX-License-Identifier: Apache-2.0
// Included in score.hip only for the R7 bounded-write experiment.
namespace {
__device__ __forceinline__ unsigned ordered(float x) {
    unsigned u = __float_as_uint(x);
    if (u == 0x80000000u) u = 0; // Equal keys for -0 and +0, as in the selector.
    return u ^ ((u >> 31) ? ~0u : 0x80000000u);
}

#ifdef R8_BOUND
#include "bound.inc"
#else
__global__ __launch_bounds__(256)
void prefix_bound(const float *prefix, const int *ks, const int *ke, float *bounds,
                  float *values, int *ids, int *counts, int *invalid, int n, int cap, int width) {
    int row = blockIdx.x, lane = threadIdx.x;
    if (ks[row] != 0 || ke[row]<n || ke[row]>width) {
        if (lane==0) {
            atomicOr(invalid,4);
            bounds[row]=INFINITY;
            counts[row]=0;
        }
        return;
    }
    __shared__ unsigned hist[256], hi, left, count;
    if (!lane) { hi=0; left=512; count=0; }
    prefix += size_t(row)*n;
    __syncthreads();
    // Two high radix bytes define a conservative lower bound. Low bits are
    // retained in FP32, so a bucket can never split a true top-512 tie.
    #pragma unroll
    for (int pass=0;pass<2;++pass) {
        hist[lane]=0;
        __syncthreads();
        for (int j=lane;j<n;j+=256) {
            float x=prefix[j];
            if (!isfinite(x)) atomicOr(invalid,1);
            unsigned key=ordered(x);
            if (pass==0 || (key & 0xff000000u)==hi)
                atomicAdd(hist+((key>>(24-pass*8))&255),1u);
        }
        __syncthreads();
        if (!lane) {
            for (int b=255;b>=0;--b) {
                if (left<=hist[b]) {
                    hi|=unsigned(b)<<(24-pass*8);
                    break;
                }
                left-=hist[b];
            }
        }
        __syncthreads();
    }
    if (!lane) bounds[row]=__uint_as_float(hi ^ ((hi>>31)?0x80000000u:~0u));
    for (int j=lane;j<n;j+=256) {
        float x=prefix[j];
        if (ordered(x)>=hi) {
            unsigned i=atomicAdd(&count,1u);
            if (i<cap) {
                values[size_t(row)*cap+i]=x;
                ids[size_t(row)*cap+i]=j;
            } else if (i==cap) atomicOr(invalid,2);
        }
    }
    __syncthreads();
    if (!lane) counts[row]=count;
    return;
}
#endif
}

extern "C" __attribute__((visibility("default")))
#ifdef R8_GUARD
int r8_checked(const detail::bf16_t* q, const uint8_t* k, const int* sf, const float* w,
               const int* lengths, const int* ks, const int* ke,
#else
int r7_compact(const detail::bf16_t* q, const uint8_t* k, const int* sf,
               const float* w, const int* ks, const int* ke,
#endif
               const float *prefix, float *bounds, float *values, int *ids,
               int *counts, int *invalid, int m, int n, int first, int cap,
               int splits, int contiguous, hipStream_t stream) {
    if (m<=0 || first%128 || first<512 || first>=n ||
        cap<513 || cap>INT_MAX/m || splits<1 || splits>(m+31)/32) return -1;
#ifndef R7_TAILS
    if (m%32 || n%128) return -1;
#endif
#ifdef R8_GUARD
    prefix_bound<<<m,256,0,stream>>>(prefix,ks,ke,bounds,values,ids,counts,invalid,first,cap,n,lengths);
#else
    prefix_bound<<<m,256,0,stream>>>(prefix,ks,ke,bounds,values,ids,counts,invalid,first,cap,n);
#endif
    auto err=hipGetLastError();
    if (err!=hipSuccess) return err;
    Compact params{bounds,ids,counts,invalid,cap,first};
#ifdef R8_GROUPING
    const int group=contiguous>>1;
    contiguous &= 1;
#else
    constexpr int group=0;
#endif
#ifdef R7_TAILS
    bf16_fp4_persistent128_q16_kernel<true,true>
        <<<((n-first+127)/128)*splits,256,0,stream>>>(q,k,sf,w,ks,ke,values,m,n,32,n,
                                                    splits,contiguous!=0,group,params);
#else
    bf16_fp4_persistent128_q16_kernel<false,false>
        <<<(n-first)/128*splits,256,0,stream>>>(q,k,sf,w,ks,ke,values,m,n,32,n,
                                               splits,contiguous!=0,group,params);
#endif
    return hipGetLastError();
}

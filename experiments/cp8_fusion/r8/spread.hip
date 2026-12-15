// SPDX-License-Identifier: Apache-2.0
// Transpose a rectangular prefix of the key axis. Restore selected column IDs
// before original-order tie repair. All permuted keys must be valid in each row.
#include <hip/hip_runtime.h>
#include <cstdint>

struct alignas(16) Pack { uint4 x; };

__device__ __forceinline__ int physical(int col,int span,int step) {
    return col<span ? (col&4095)*step+(col>>12) : col;
}
__global__ void rearrange(const Pack* __restrict__ k,const int* __restrict__ sf,
                          Pack* __restrict__ shuffled,int* __restrict__ scales,
                          int n,int stride) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=4*n) return;
    int src=physical(i>>2,stride<<12,stride);
    shuffled[i]=k[src*4+(i&3)];
    if (!(i&3)) scales[i>>2]=sf[src];
}
#ifdef R8_TWIN
constexpr int RestoreThreads=256;
#else
constexpr int RestoreThreads=512;
#endif
__global__ __launch_bounds__(RestoreThreads)
void restore(int* selected,const int* start,const int* stop,int* status,
                        int stride) {
    int row=blockIdx.x, i=row*512+threadIdx.x;
    const int span=stride<<12;
    if (!threadIdx.x && (start[row]!=0 || stop[row]<span)) atomicOr(status,128);
    // Do not read an unfilled/overflowed row or the tail of a boundary tie.
    // The selector marks rows for repair. The driver initializes the temporary
    // selection before launch, and repair replaces every uncertain row.
    #pragma unroll
    for(int off=0;off<512;off+=RestoreThreads) {
        int j=selected[i+off];
        if(j>=0 && j<span) selected[i+off]=physical(j,span,stride);
    }
}
extern "C" int r8_spread(const Pack* k,const int* sf,Pack* out,int* scales,
                         int n,int stride,hipStream_t stream) {
    if (stride<2 || stride>n/4096 || n>262144 || ((uintptr_t(k)|uintptr_t(out))&15)) return -1;
    rearrange<<<(n*4+255)/256,256,0,stream>>>(k,sf,out,scales,n,stride);
    return hipGetLastError();
}
extern "C" int r8_restore(int* selected,const int* start,const int* stop,int* status,
                          int m,int stride,hipStream_t stream) {
    if (stride<2 || stride>64 || m<=0 || m>4096) return -1;
    restore<<<m,RestoreThreads,0,stream>>>(selected,start,stop,status,stride);
    return hipGetLastError();
}

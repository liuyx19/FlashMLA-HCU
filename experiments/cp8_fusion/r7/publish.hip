// SPDX-License-Identifier: Apache-2.0
#include <hip/hip_runtime.h>
#include <cstdint>

// Only for fully populated, zero-based, exact 512-sets. The caller verifies
// offsets, length, ties and the score selection before launching this kernel.
template<class Slot>
__global__ __launch_bounds__(512)
void publish(const int* chosen,const Slot* slots,int* page,int* raw,int page_stride,int raw_stride) {
    int r=blockIdx.x, t=threadIdx.x, x=chosen[r*512+t];
    __shared__ int scratch[512];
    #pragma unroll
    for (int size=2;size<=512;size*=2) {
        #pragma unroll
        for (int j=size/2;j;j/=2) {
            int other;
            if (j>=64) {
                scratch[t]=x;
                __syncthreads();
                other=scratch[t^j];
                __syncthreads();
            } else {
                other=__shfl_xor(x,j,64);
            }
            x=(((t&size)!=0)^((t&j)!=0)) ? max(x,other) : min(x,other);
        }
    }
    page[r*page_stride+t]=int(slots[x]);
    if (raw) raw[r*raw_stride+t]=x;
    return;
}

extern "C" int r7_publish(const int* chosen,const void* slots,int* page,int* raw,
                           int rows,int bytes,int ps,int rs,hipStream_t s) {
    if (rows<=0 || ps<512 || (raw && rs<512)) return -1;
    if (bytes==4)
        publish<<<rows,512,0,s>>>(chosen,(const int*)slots,page,raw,ps,rs);
    else if (bytes==8)
        publish<<<rows,512,0,s>>>(chosen,(const long long*)slots,page,raw,ps,rs);
    else return -2;
    return hipGetLastError();
}

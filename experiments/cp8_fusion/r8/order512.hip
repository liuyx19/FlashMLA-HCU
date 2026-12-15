// SPDX-License-Identifier: Apache-2.0
// One wave per query. A lane keeps eight elements at stride 64.
#include <hip/hip_runtime.h>
#include <cstdint>

namespace {
template<class Slot, int Waves>
__global__ __launch_bounds__(Waves*64)
void publish(const int* chosen,const Slot* slots,int* page,int* raw,int ps,int rs,int m) {
    int row=blockIdx.x*Waves+(threadIdx.x>>6);
    if (row>=m) return;
    int lane=threadIdx.x&63;
    int x[8];
    #pragma unroll
    for (int i=0;i<8;++i) x[i]=chosen[512*row+lane+i*64];
    #pragma unroll
    for (int size=2;size<=512;size*=2) {
        // The three largest distances connect registers in a single lane.
        #pragma unroll
        for (int gap=size/2;gap>=64;gap/=2) {
            #pragma unroll
            for (int i=0;i<8;++i) {
                int dst=i^(gap>>6);
                if (dst>i) {
                    int a=x[i],b=x[dst];
                    bool desc=(i*64)&size;
                    x[i]=desc?max(a,b):min(a,b);
                    x[dst]=desc?min(a,b):max(a,b);
                }
            }
        }
        #pragma unroll
        for (int j=(size>=64?32:size/2);j;j/=2) {
            #pragma unroll
            for (int i=0;i<8;++i) {
                int other=__shfl_xor(x[i],j,64);
                bool upper=(((64*i+lane)&size)!=0)^((lane&j)!=0);
                x[i]=upper?max(x[i],other):min(x[i],other);
            }
        }
    }
    #pragma unroll
    for (int i=0;i<8;++i) {
        page[ps*row+lane+i*64]=int(slots[x[i]]);
        if (raw) raw[rs*row+lane+i*64]=x[i];
    }
}
}

extern "C" int r8_order512(const int* chosen,const void* slots,int* page,int* raw,
                            int m,int bytes,int ps,int rs,int waves,hipStream_t s) {
    if (m<1 || m>4096 || (bytes!=4 && bytes!=8) || ps<512 || (raw && rs<512)
            || ps>INT32_MAX/m || (raw && rs>INT32_MAX/m)) return -1;
    #define SORT(S,W) publish<S,W><<<(m+W-1)/W,64*W,0,s>>>(chosen,(const S*)slots,page,raw,ps,rs,m)
    #define LAUNCH(W) if (bytes==4) SORT(int,W); else SORT(int64_t,W)
    switch(waves) {
        case 1: LAUNCH(1); break;
        case 2: LAUNCH(2); break;
        case 4: LAUNCH(4); break;
        default: return -1;
    }
    return hipGetLastError();
}

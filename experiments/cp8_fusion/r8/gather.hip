// SPDX-License-Identifier: Apache-2.0
// Each valid page stores all FP4 rows before its per-row, packed scale words.
#include <hip/hip_runtime.h>
#include <cstdint>

template<class Index, bool both>
__global__ void read_rows(const uint4* pages,const Index* map,uint4* key,int* scales,
                          uint4* dense,int* exps,int* bad,int n,int step,int size,int count) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x);
    if (i>=4*n) return;
    int j=i>>2;
    int orig=j<(step<<12) ? (j&4095)*step+(j>>12) : j;
    Index slot=map[orig];
    if (slot<0 || slot>=Index(size)*count) {
        if (!(i&3)) atomicOr(bad,1);
        key[i]={};
        if (!(i&3)) scales[j]=0;
        if constexpr (both) {
            dense[orig*4+(i&3)]={};
            if (!(i&3)) exps[orig]=0;
        }
        return;
    }
    int page=slot/size, row=slot%size;
    const uint4* base=pages+size_t(page)*size*17/4;
    uint4 data=base[4*row+(i&3)];
    key[i]=data;
    if constexpr (both) dense[orig*4+(i&3)]=data;
    if (!(i&3)) {
        int v=reinterpret_cast<const int*>(base+4*size)[row];
        scales[j]=v;
        if constexpr (both) exps[orig]=v;
    }
}

extern "C" int r8_gather(const uint4* pages,const void* map,uint4* key,int* scales,
                         uint4* dense,int* exps,int* bad,int n,int step,int size,int count,
                         int bytes,hipStream_t stream) {
    if (n<=0 || n>262144 || step<0 || step>n/4096 || (size!=64 && size!=128)
        || count<=0 || count>INT32_MAX/size || (bytes!=4 && bytes!=8) || !bad
        || !pages || !map || !key || !scales || bool(dense)!=bool(exps)
        || ((uintptr_t(key)|uintptr_t(pages)|uintptr_t(dense))&15)
        || (uintptr_t(map)&(bytes-1)) || ((uintptr_t(scales)|uintptr_t(bad)|uintptr_t(exps))&3)) return -1;
    #define GO(T,B) read_rows<T,B><<<(4*n+255)/256,256,0,stream>>>(pages,static_cast<const T*>(map),\
                               key,scales,dense,exps,bad,n,step,size,count)
    if (bytes==4) { if (dense) { GO(int,true); } else { GO(int,false); } }
    else { if (dense) { GO(int64_t,true); } else { GO(int64_t,false); } }
    return hipGetLastError();
}

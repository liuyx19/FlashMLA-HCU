// SPDX-License-Identifier: Apache-2.0
#include <hip/hip_runtime.h>
#include <cstdint>

template<class T> __global__ __launch_bounds__(256)
void mark(const T* indices,int* mask,int n,int shift,int pages) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) {
        T slot=indices[i];
        if (slot>=0 && (slot>>shift)<pages)
            atomicAdd(mask+int(slot>>shift),1);
    }
}

// One wave per contiguous group. The first wave scans the four populations.
__global__ __launch_bounds__(256)
void compact(const int* mask,long long* selected,int pages,int cap) {
    int t=threadIdx.x, wave=t/64, lane=t%64;
    __shared__ int starts[5];
    if (!t) starts[4]=0;
    __syncthreads();
    for (int row=0;row<pages;row+=256) {
        int p=row+t;
        bool active=p<pages && mask[p]!=0;
        unsigned long long bits=__ballot(active);
        int prefix=__popcll(bits & ((1ull<<lane)-1));
        if (lane==0) starts[wave]=__popcll(bits);
        __syncthreads();
        if (!t) {
            int next=starts[4];
            #pragma unroll
            for (int i=0;i<4;++i) {
                int size=starts[i];
                starts[i]=next;
                next+=size;
            }
            starts[4]=next;
        }
        __syncthreads();
        int index=starts[wave]+prefix;
        if (active && index<cap) selected[index]=p;
        __syncthreads();
    }
    for (int i=starts[4]+t;i<cap;i+=256) selected[i]=-1;
}

extern "C" int r7_mark(const void* input,int* mask,int bytes,int n,int page,int pages,
                        hipStream_t s) {
    if (page<=0 || (page&(page-1)) || pages<=0 || n<0) return -1;
    int shift=__builtin_ctz(unsigned(page));
    auto err=hipMemsetAsync(mask,0,pages*sizeof(int),s);
    if (err!=hipSuccess || !n) return err;
    if (bytes==4)
        mark<<<(n+255)/256,256,0,s>>>((const int*)input,mask,n,shift,pages);
    else if (bytes==8)
        mark<<<(n+255)/256,256,0,s>>>((const long long*)input,mask,n,shift,pages);
    else return -2;
    return hipGetLastError();
}

extern "C" int r7_pages(const int* mask,long long* out,int n,int cap,hipStream_t s) {
    if (n<=0 || cap<=0) return -1;
    compact<<<1,256,0,s>>>(mask,out,n,cap);
    return hipGetLastError();
}

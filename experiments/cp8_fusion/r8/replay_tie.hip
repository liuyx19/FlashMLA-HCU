// SPDX-License-Identifier: Apache-2.0
// Only for a tie at a fully covered boundary. Short rows need the raw scorer.
#include <hip/hip_runtime.h>

__global__ void replay_tie(const float* vals,const int* ids,const int* used,
                            const int* rows,float* out,int cap,int width,int step) {
    int r=rows[blockIdx.y];
    const int n=used[r];
    for (int i=threadIdx.x+blockIdx.x*blockDim.x;i<n;i+=gridDim.x*blockDim.x) {
        int at=r*cap+i,c=ids[at];
        if (c<(step<<12)) c=(c&4095)*step+(c>>12);
        if (unsigned(c)<unsigned(width)) out[blockIdx.y*width+c]=vals[at];
    }
}

extern "C" int r8_tie(const float* vals,const int* ids,const int* used,const int* rows,
                      float* out,int count,int cap,int width,int stride,hipStream_t stream) {
    if (count<1 || count>32 || cap<512 || cap>width || width>262144 ||
        stride<0 || stride>width/4096) return -1;
    replay_tie<<<dim3(64,count),256,0,stream>>>(vals,ids,used,rows,out,cap,width,stride);
    return hipGetLastError();
}

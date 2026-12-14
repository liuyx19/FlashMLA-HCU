// SPDX-License-Identifier: Apache-2.0
#include <hip/hip_runtime.h>
#include <cstdint>

static __device__ __forceinline__ float max64(float v) {
    #pragma unroll
    for (int d=1;d<64;d*=2) v=fmaxf(v,__shfl_xor(v,d,64));
    return v;
}

template<int N,int Threads>
__global__ __launch_bounds__(Threads)
void quantize(const uint16_t* __restrict__ src,int8_t* __restrict__ dst,float* scales) {
    constexpr int K=N/Threads;
    static_assert(K*Threads==N && K%4==0);
    constexpr int Waves=Threads/64;
    int t=threadIdx.x, base=blockIdx.x*N, lane=t&63;
    __shared__ float peaks[Waves];
    float values[K], mx=1.e-10f;
    #pragma unroll
    for (int i=0;i<K;i+=4) {
        uint64_t w=*reinterpret_cast<const uint64_t*>(src+base+i*Threads+4*t);
        #pragma unroll
        for (int j=0;j<4;++j) {
            float v=__uint_as_float(unsigned(w>>(16*j))<<16);
            values[i+j]=v;
            mx=fmaxf(mx,fabsf(v));
        }
    }
    mx=max64(mx);
    if (!lane) peaks[t/64]=mx;
    __syncthreads();
    mx=max64(lane<Waves ? peaks[lane] : 0.f);
    if (!t) scales[blockIdx.x]=mx/127.f;
    float factor=127.f/mx;
    #pragma unroll
    for (int i=0;i<K;i+=4) {
        unsigned bits=0;
        #pragma unroll
        for (int j=0;j<4;++j) {
            int code=int(nearbyintf(values[i+j]*factor));
            bits|=(unsigned(code)&255u)<<(8*j);
        }
        *reinterpret_cast<unsigned*>(dst+base+i*Threads+4*t)=bits;
    }
    return;
}

extern "C" int r7_quant(const uint16_t* x,int8_t* out,float* scales,int m,int n,hipStream_t s) {
    if (m<1 || (uintptr_t(x)&7) || (uintptr_t(out)&3)) return -1;
    if (n==1280) quantize<1280,64><<<m,64,0,s>>>(x,out,scales);
    else if (n==5120) quantize<5120,256><<<m,256,0,s>>>(x,out,scales);
    else if (n==8192) quantize<8192,256><<<m,256,0,s>>>(x,out,scales);
    else return -2;
    return hipGetLastError();
}

// SPDX-License-Identifier: Apache-2.0
#include <hip/hip_runtime.h>
#include <cstdint>
using i4=int __attribute__((ext_vector_type(4)));
using f4=float __attribute__((ext_vector_type(4)));
using i2=int __attribute__((ext_vector_type(2)));
constexpr int loops=4096,chains=8;

template<bool bf>
__global__ void mmac_peak(int *out) {
    i2 a=bf?i2{0x3f803f80,0x3f803f80}:i2{0x1010101,0x1010101};
    i4 c[chains]={};
    f4 d[chains]={};
    for (int k=0;k<loops;k++) {
        #pragma unroll
        for (int j=0;j<chains;j++) {
            if constexpr (bf)
                asm volatile("v_mmac_f32_16x16x16_bf16 %0, %1, %1, %0":"+v"(d[j]):"v"(a));
            else
                asm volatile("v_mmac_i32_16x16x32_i8 %0, %1, %1, %0":"+v"(c[j]):"v"(a));
        }
    }
    int val=0;
    #pragma unroll
    for (int j=0;j<chains;j++) val+=bf ? int(d[j][0]) : c[j][0];
    out[blockIdx.x*blockDim.x+threadIdx.x]=val;
    return;
}
__global__ void copy16(const i4 *src,i4 *dst) {
    int base=blockIdx.x*2048+threadIdx.x;
    #pragma unroll
    for (int i=0;i<8;++i) dst[base+i*256]=src[base+i*256];
    return;
}

extern "C" int measure_roof(const i4* src,void* out,int blocks,int kind,hipStream_t stream) {
    if (!kind) mmac_peak<false><<<blocks,256,0,stream>>>((int*)out);
    else if (kind==1) mmac_peak<true><<<blocks,256,0,stream>>>((int*)out);
    else copy16<<<blocks,256,0,stream>>>(src,(i4*)out);
    return hipGetLastError();
}

extern "C" int active_blocks(const char *path,const char *symbol,int threads,int lds) {
    hipModule_t obj;
    hipFunction_t fn;
    int count=0;
    if (hipModuleLoad(&obj,path)) return -1;
    if (hipModuleGetFunction(&fn,obj,symbol)) count=-2;
    else if (hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&count,fn,threads,lds)) count=-3;
    if (hipModuleUnload(obj)) return -4;
    return count;
}

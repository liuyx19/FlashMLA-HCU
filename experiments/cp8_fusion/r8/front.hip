// SPDX-License-Identifier: Apache-2.0
#include "tail.hip"
#include "quant.hip"

__global__ void prepare_front(LiveWeights args,const uint16_t* norm,
                              LiveWeights* slot,uint16_t* fixed) {
    if (!threadIdx.x) *slot=args;
    #pragma unroll
    for (int i=threadIdx.x;i<1280;i+=256) fixed[i]=norm[i];
    return;
}

extern "C" int r8_stage(const uint16_t* x,const I2* a,const float* as,const I2* b,
                        const float* bs,const I2* idx,const float* is,const int64_t* pos,
                        const float* table,const uint16_t* norm,LiveWeights* slot,
                        uint16_t* fixed,I2* qa,float* sx,int m,hipStream_t stream) {
    if (m<1 || m>16 || !slot || !fixed) return -1;
    int rc=r7_quant(x,reinterpret_cast<int8_t*>(qa),sx,m,5120,stream);
    if (rc) return rc;
    prepare_front<<<1,256,0,stream>>>({a,b,idx,as,bs,is,pos,table},norm,slot,fixed);
    return hipGetLastError();
}

extern "C" int r8_project_a(const I2* slot,const I2* qa,const float* sx,hip_bfloat16* qkv,
                            int m,hipStream_t stream) {
    if (m<1 || m>16) return -1;
    tail_mm<5120,1792,4,2,false><<<112,256,0,stream>>>(qa,slot,sx,nullptr,qkv,nullptr,nullptr,m);
    return hipGetLastError();
}

extern "C" int r8_project_b(const I2* slot,const I2* qb,const float* sy,hip_bfloat16* z,
                            hip_bfloat16* index,int m,hipStream_t stream) {
    if (m<1 || m>16) return -1;
    if (index) {
        tail_mm<1280,32768,8,1,true,true><<<2304,512,0,stream>>>(
            qb,slot,sy,nullptr,z,nullptr,nullptr,m,nullptr,nullptr,index);
    } else {
        tail_mm<1280,32768,8,1,true><<<2048,512,0,stream>>>(
            qb,slot,sy,nullptr,z,nullptr,nullptr,m);
    }
    return hipGetLastError();
}

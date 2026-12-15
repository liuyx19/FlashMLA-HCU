// SPDX-License-Identifier: Apache-2.0
#include "tail.hip"
#include "quant.hip"

extern "C" int r8_output(const I2* x, const I2* w, const float* sx, const float* sw,
                         const I2* v, const float* sv, hip_bfloat16* z,
                         I2* q, float* s, hip_bfloat16* out, int m, hipStream_t stream) {
    if (m<1 || m>16) return -1;
    int rc=choose<4096,8192,false>(x,w,sx,sw,z,nullptr,nullptr,m,1,stream);
    if (rc) return rc;
    rc=r7_quant(reinterpret_cast<const uint16_t*>(z),reinterpret_cast<int8_t*>(q),
                s,m,8192,stream);
    if (rc) return rc;
    return choose<8192,5120,false>(q,v,s,sv,out,nullptr,nullptr,m,1,stream);
}

extern "C" int r8_input(const uint16_t* x, I2* q, float* s, const I2* w, const float* sw,
                        hip_bfloat16* out, int m, hipStream_t stream) {
    if (m<1 || m>16) return -1;
    int rc=r7_quant(x,reinterpret_cast<int8_t*>(q),s,m,5120,stream);
    if (rc) return rc;
    return choose<5120,1792,false>(q,w,s,sw,out,nullptr,nullptr,m,2,stream);
}

extern "C" int r8_index(const I2* x,const I2* w,const float* sx,const float* sw,
                        hip_bfloat16* out,int m,hipStream_t stream) {
    if (m<1 || m>16) return -1;
    return choose<1280,4096,false>(x,w,sx,sw,out,nullptr,nullptr,m,1,stream);
}

#ifdef R8_DUAL
extern "C" int r8_dual(const I2* x,const I2* w,const float* sx,const float* sw,
                       hip_bfloat16* out,const int64_t* p,const float* f,
                       const I2* kw,const float* ksw,hip_bfloat16* kz,
                       int m,int cfg,hipStream_t s) {
    if (m<1 || m>16 || !p || !f || !kw || !ksw || !kz) return -1;
    if (cfg==0) {
        int rc=choose<1280,32768,true>(x,w,sx,sw,out,p,f,m,3,s);
        if (rc) return rc;
        return choose<1280,4096,false>(x,kw,sx,ksw,kz,nullptr,nullptr,m,1,s);
    }
    if (cfg==1)
        tail_mm<1280,32768,8,1,true,true><<<2304,512,0,s>>>(x,w,sx,sw,out,p,f,m,kw,ksw,kz);
    else if (cfg==2)
        tail_mm<1280,32768,4,2,true,true><<<2304,256,0,s>>>(x,w,sx,sw,out,p,f,m,kw,ksw,kz);
    else if (cfg==3)
        tail_mm<1280,32768,2,4,true,true><<<2304,128,0,s>>>(x,w,sx,sw,out,p,f,m,kw,ksw,kz);
    else return -2;
    return hipGetLastError();
}
#endif

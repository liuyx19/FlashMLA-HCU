// SPDX-License-Identifier: Apache-2.0
#include "tail.hip"
#include "quant.hip"
__global__ void refresh_output(OutputArgs* target, OutputArgs current) {
    if (!threadIdx.x) *target=current;
}
extern "C" int r8_back_set(OutputArgs* desc, const I2* x, const I2* w, const float* sx,
                           const float* sw, const I2* v, const float* sv, hip_bfloat16* out,
                           hipStream_t stream) {
    OutputArgs current{x,w,v,sx,sw,sv,out};
    refresh_output<<<1,64,0,stream>>>(desc,current);
    return hipGetLastError();
}
extern "C" int r8_back_run(const I2* desc, hip_bfloat16* z,I2* y,float* s,
                           int m, hipStream_t stream) {
    if (m<1 || m>16) return -1;
    int rc=choose<4096,8192,false>(nullptr,desc,nullptr,nullptr,z,nullptr,nullptr,m,1,stream);
    if (rc) return rc;
    rc=r7_quant(reinterpret_cast<const uint16_t*>(z),reinterpret_cast<int8_t*>(y),s,m,8192,stream);
    if (rc) return rc;
    return choose<8192,5120,false>(y,desc,s,nullptr,nullptr,nullptr,nullptr,m,1,stream);
}

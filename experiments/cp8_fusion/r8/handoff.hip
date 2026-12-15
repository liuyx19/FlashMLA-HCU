// SPDX-License-Identifier: Apache-2.0
// Host-side dispatch for a single compact band. Keep the original M19
// tie-breaking kernel and the exact publisher, including raw logical indices.
#include <climits>
#include "repair.hip"
using Publish=int (*)(const int*,const void*,int*,int*,int,int,int,int,hipStream_t);

extern "C" int r8_handoff(const uint4* q,const void* k,const void* sf,const float* w,
                           const int* low,const int* high,const int* state,uint4* out,
                           uint4* scratch,Score score,Select choose,Publish publish,
                           const void* slots,int* pages,int* raw,
                           int m,int width,int bytes,int ps,int rs,int capacity,
                           hipStream_t stream) {
    if (!state || !out || !publish || !pages || !slots || !score || m<=0 || m>4096 ||
        width<512 || width>262144 || width%4 || (bytes!=4 && bytes!=8) || ps<512 ||
        (raw && rs<512) || ps>INT_MAX/m || rs>INT_MAX/m || capacity<0) return -1;
    int host[2];
    if (hipMemcpyAsync(host,state,sizeof(host),hipMemcpyDeviceToHost,stream)!=hipSuccess ||
        hipStreamSynchronize(stream)!=hipSuccess) return -2;
    int code=host[0],count=host[1];
    if (code==8 && count>0 && count<=32 && count<=m) {
        if (!choose || !scratch || capacity<count*(8328+4*(width+512))) return 33;
        int err=r8_repair(q,k,sf,w,low,high,state+2,out,scratch,score,choose,
                          m,width,count,capacity,stream);
        if (err) return -3;
    } else if (code || count) {
        // The original handler decides whether to use the dense fallback.
        return 33;
    }
    int err=publish(reinterpret_cast<const int*>(out),slots,pages,raw,m,bytes,ps,rs,stream);
    return err ? -4 : count;
}

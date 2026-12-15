// SPDX-License-Identifier: Apache-2.0
// LightOp ragged selection takes framework tensors. Keep the exact native
// selection call between these two small launchers.
#include "repair.hip"

extern "C" int r8_score_rows(const uint4* q,const void* k,const void* sf,const float* w,
                              const int* ks,const int* ke,const int* rows,uint4* scratch,
                              float* logits,int* limits,Score score,
                              int m,int n,int count,hipStream_t stream) {
    if (m<=0 || m>4096 || n<512 || n>262144 || n%4 || count<1 || count>32 ||
        count>m || !score || ((uintptr_t(q)|uintptr_t(scratch))&15)) return -1;
    auto* weight=reinterpret_cast<float*>(scratch+count*512);
    read_query<<<count,256,0,stream>>>(q,w,ks,ke,rows,scratch,weight,limits,limits+count,m);
    int rc=hipGetLastError();
    if (rc) return rc;
    return score(scratch,k,sf,weight,limits,limits+count,logits,count,n,n,1,1,stream);
}

extern "C" int r8_put_rows(const uint4* selected,const int* rows,uint4* out,
                            int count,hipStream_t stream) {
    if (count<1 || count>32 || ((uintptr_t(selected)|uintptr_t(out))&15)) return -1;
    write_top<<<count,128,0,stream>>>(selected,rows,out);
    return hipGetLastError();
}

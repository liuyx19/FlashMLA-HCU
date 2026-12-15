// SPDX-License-Identifier: Apache-2.0
// Only the permutation of live staging pages is reused, never KV contents.
#include <hip/hip_runtime.h>
#include <cstdint>

namespace {
template<class Slot>
__global__ void check_slots(const Slot* slots, const int* read, const int* selected,
                            int* identity, int* seen, int* status, int n, int max_pages) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i>=n) return;
    int page=selected[i>>7];
    bool bad=unsigned(page)>=unsigned(max_pages);
    if (!bad) {
        if (!(i&127)) bad=atomicExch(seen+page,1)!=0;
        int expected=page*128+(i&127);
        bad|=read[i]!=expected || slots[i]!=expected;
    }
    identity[i]=i;
    if (bad) atomicOr(status,1024);
}
}

extern "C" int r8_check_slots(const void* slots,const int* read,const int* selected,
                              int* identity,int* seen,int* status,
                              int n,int bytes,int max_pages,hipStream_t stream) {
    if (n<1 || n>262144 || (bytes!=4 && bytes!=8) || max_pages<1 || max_pages>(1<<23))
        return -1;
    int rc=hipMemsetAsync(seen,0,max_pages*4,stream);
    if (rc) return rc;
    int grid=(n+255)/256;
    if (bytes==8)
        check_slots<<<grid,256,0,stream>>>((const int64_t*)slots,read,selected,identity,seen,status,n,max_pages);
    else
        check_slots<<<grid,256,0,stream>>>((const int*)slots,read,selected,identity,seen,status,n,max_pages);
    return hipGetLastError();
}

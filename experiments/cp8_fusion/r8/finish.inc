// SPDX-License-Identifier: Apache-2.0
struct Mapping {
    const void* slots;
    int *page, *raw;
    int bytes, ps, rs;
};

__device__ __forceinline__ void sort_and_publish(Mapping map,int r,int t,int* scratch) {
    int a=scratch[t], b=scratch[t+256];
    __syncthreads();
    #pragma unroll
    for (int size=2;size<=512;size*=2) {
        #pragma unroll
        for (int stride=size/2;stride;stride/=2) {
            if (stride==256) {
                int u=min(a,b);
                b=max(a,b);
                a=u;
                continue;
            }
            int x,y;
            if (stride>=64) {
                scratch[t]=a;
                scratch[t+256]=b;
                __syncthreads();
                x=scratch[t^stride];
                y=scratch[(t^stride)+256];
                __syncthreads();
            } else {
                x=__shfl_xor(a,stride);
                y=__shfl_xor(b,stride);
            }
            a=(((t&size)!=0)^((t&stride)!=0)) ? max(a,x) : min(a,x);
            b=((((t+256)&size)!=0)^((t&stride)!=0)) ? max(b,y) : min(b,y);
        }
    }
    #pragma unroll
    for (int i=0;i<2;i++) {
        int id=i?b:a;
        int phys=map.bytes==4 ? static_cast<const int*>(map.slots)[id] :
                                int(static_cast<const int64_t*>(map.slots)[id]);
        map.page[r*map.ps+i*256+t]=phys;
        if (map.raw) map.raw[r*map.rs+i*256+t]=id;
    }
}

// SPDX-License-Identifier: Apache-2.0
// R8 conservative high bits of a monotone key. The clamp only coalesces buckets.
__global__ __launch_bounds__(256)
void prefix_bound(const float *prefix, const int *ks, const int *ke, float *bounds,
                  float *values, int *ids, int *counts, int *invalid, int n, int cap, int width,
                  const int *lengths=nullptr) {
    constexpr int bins=1024, replicas=R8_BOUND;
#ifdef R8_RANK
    // A sample rank can overshoot. The matching selector must enqueue every
    // row below 512 for dense repair. Never accept an undersized output.
    constexpr unsigned rank=R8_RANK;
    static_assert(rank>0 && rank<=512);
#else
    constexpr unsigned rank=512;
#endif
    int row=blockIdx.x, t=threadIdx.x, wave=t/64, lane=t%64;
    if (!t && lengths && lengths[row]!=ke[row]) atomicOr(invalid,32);
    if (ks[row]!=0 || ke[row]<n || ke[row]>width) {
        if (!t) {
            atomicOr(invalid,4);
            bounds[row]=INFINITY;
            counts[row]=0;
        }
        return;
    }
    __shared__ unsigned hist[replicas][bins], totals[4], hi, count;
    prefix+=size_t(row)*n;
    unsigned upper=ordered(prefix[t])>>16;
    #pragma unroll
    for (int d=32;d>0;d/=2) upper=max(upper,__shfl_xor(upper,d));
    if (!lane) totals[wave]=upper;
    if (!t) count=0;
    #pragma unroll
    for (int h=0;h<replicas;h++)
        for (int j=0;j<4;j++) hist[h][t+256*j]=0;
    __syncthreads();
    int base=max(0,int(max(max(totals[0],totals[1]),max(totals[2],totals[3])))-768);
    bool bad=false;
    for (int j=t;j<n;j+=256) {
        float x=prefix[j];
        bad|=!isfinite(x);
        int index=max(0,min(bins-1,int(ordered(x)>>16)-base));
        atomicAdd(&hist[wave%replicas][index],1u);
    }
    if (bad) atomicOr(invalid,1);
    __syncthreads();
    unsigned freq[4]={}, total=0;
    #pragma unroll
    for (int j=0;j<4;j++) {
        #pragma unroll
        for (int h=0;h<replicas;h++) freq[j]+=hist[h][bins-1-t*4-j];
        total+=freq[j];
    }
    unsigned scan=total;
    #pragma unroll
    for (int d=1;d<64;d*=2) {
        unsigned prev=__shfl_up(scan,d);
        if (lane>=d) scan+=prev;
    }
    if (lane==63) totals[wave]=scan;
    __syncthreads();
    unsigned before=scan-total;
    #pragma unroll
    for (int h=0;h<3;h++) if (wave>h) before+=totals[h];
    if (before<rank && before+total>=rank) {
        int at=bins-1-t*4;
        for (int j=0;j<3;j++) {
            before+=freq[j];
            if (before<rank) --at;
        }
        // Bucket zero includes all values below base. Its conservative bound
        // is -infinity, which will trigger the dense path on over-capacity.
        hi=at ? unsigned(base+at)<<16 : ordered(-INFINITY);
    }
    __syncthreads();
    unsigned limit=hi;
#ifdef R8_REFINE
    // Saturated edge buckets can cover both signs. Resolve those rows using
    // the same two most significant bytes as the original R7 histogram.
    if (limit==ordered(-INFINITY) || int(limit>>16)==base+bins-1) {
        __shared__ unsigned left;
        __syncthreads();
        if (!t) { left=rank; hi=0; }
        #pragma unroll
        for (int pass=0;pass<2;++pass) {
            hist[0][t]=0;
            __syncthreads();
            for (int j=t;j<n;j+=256) {
                unsigned key=ordered(prefix[j]);
                if (!pass || (key&0xff000000u)==hi)
                    atomicAdd(&hist[0][(key>>(24-pass*8))&255],1u);
            }
            __syncthreads();
            if (!t) {
                for (int b=255;b>=0;--b) {
                    if (left<=hist[0][b]) {
                        hi|=unsigned(b)<<(24-pass*8);
                        break;
                    }
                    left-=hist[0][b];
                }
            }
            __syncthreads();
        }
        limit=hi;
    }
#endif
    if (!t) bounds[row]=__uint_as_float(limit^((limit>>31)?0x80000000u:~0u));
    for (int j=t;j<n;j+=256) {
        float x=prefix[j];
        if (ordered(x)>=limit) {
            unsigned pos=atomicAdd(&count,1u);
            if (pos<cap) {
#ifdef R8_AOS
                reinterpret_cast<int2*>(values)[size_t(row)*cap+pos]=make_int2(__float_as_int(x),j);
#else
                values[size_t(row)*cap+pos]=x;
                ids[size_t(row)*cap+pos]=j;
#endif
            } else if (pos==cap) atomicOr(invalid,2);
        }
    }
    __syncthreads();
    if (!t) counts[row]=count;
}

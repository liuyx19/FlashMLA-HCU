// SPDX-License-Identifier: Apache-2.0
#include <hip/hip_runtime.h>
#include <cstdint>
#ifdef R8_FINISH
#include "finish.inc"
#endif

static __device__ __forceinline__ unsigned key(float x) {
    unsigned u=__float_as_uint(x==0.0f ? 0.0f : x);
    return u^((u>>31)?~0u:0x80000000u);
}

// A tie crossing the cutoff requires the original selector. Queue only those
// rows for recomputation when the caller supplies the extended status buffer.
template<bool track>
__global__ __launch_bounds__(256) void select512(const float* values, const int* ids,
                                        const int* lengths, int* out, int* status, int cap
#ifdef R8_FINISH
                                        ,Mapping map
#elif defined(R8_UNDO)
                                        ,const int* start, const int* stop, int stride
#endif
                                        ) {
    int r=blockIdx.x, t=threadIdx.x;
#ifdef R8_UNDO
    int span=stride<<12;
    if (!t && (start[r]!=0 || stop[r]<span)) atomicOr(status,128);
#endif
    int len=lengths[r];
#ifdef R8_RESAMPLE
    if (len<512 && track) {
        if (!t) {
#ifdef R8_MARK_SHORT
            atomicOr(status,8|256);
#else
            atomicOr(status,8);
#endif
            int at=atomicAdd(status+1,1);
            status[2+at]=r;
        }
        return;
    }
#endif
    if (len<512 || len>cap) {
        if (!t) atomicOr(status,16);
        return;
    }
    size_t base=size_t(r)*cap;
    __shared__ unsigned hist[256], prefix, left, count;
#ifdef R8_BINS
    __shared__ unsigned local[256][R8_BINS];
#endif
    if (!t) { prefix=0; left=512; count=0; }
#ifdef R8_HOLD
    unsigned held[R8_HOLD];
    #pragma unroll
    for (int i=0;i<R8_HOLD;++i) {
        int j=t+i*256;
        held[i]=j<len ? key(values[base+j]) : 0;
    }
#endif
    __syncthreads();
    #pragma unroll
    for (int pass=0;pass<4;++pass) {
        unsigned higher=pass==0 ? 0u : (~0u<<(32-8*pass));
        int shift=24-8*pass;
        hist[t]=0;
#ifdef R8_BINS
        if (pass==0) {
            #pragma unroll
            for(int s=0;s<R8_BINS;++s) local[t][s]=0;
        }
#endif
        unsigned p=prefix, rem=left;
        __syncthreads();
#ifdef R8_HOLD
        auto add=[&](unsigned v) {
#else
        for (int j=t;j<len;j+=256) {
#ifdef R8_AOS
            unsigned v=key(values[2*(base+j)]);
#else
            unsigned v=key(values[base+j]);
#endif
#endif
            if ((v&higher)==p) {
#ifdef R8_BINS
                if (pass==0) atomicAdd(&local[v>>24][t&(R8_BINS-1)],1u);
                else
#endif
                    atomicAdd(hist+((v>>shift)&255),1u);
            }
#ifdef R8_HOLD
        };
        #pragma unroll
        for (int i=0;i<R8_HOLD;++i) {
            if (t+i*256<len) add(held[i]);
        }
        for (int j=t+256*R8_HOLD;j<len;j+=256) add(key(values[base+j]));
#else
        }
#endif
        __syncthreads();
#ifdef R8_BINS
        if (pass==0) {
            unsigned n=0;
            #pragma unroll
            for(int s=0;s<R8_BINS;++s) n+=local[t][s];
            hist[t]=n;
            __syncthreads();
        }
#endif
        if (t<64) {
            // Disjoint buckets, descending unsigned order.
            int hi=255-4*t;
            unsigned sum=hist[hi]+hist[hi-1]+hist[hi-2]+hist[hi-3];
            unsigned scan=sum;
            #pragma unroll
            for (int s=1;s<64;s*=2) {
                unsigned y=__shfl_up(scan,s);
                if (t>=s) scan+=y;
            }
            if (scan>=rem && scan-sum<rem) {
                rem-=scan-sum;
                #pragma unroll
                for (int u=0;u<4;++u) {
                    unsigned c=hist[hi-u];
                    if (c>=rem) {
                        prefix=p|(unsigned(hi-u)<<shift);
                        left=rem;
                        break;
                    }
                    rem-=c;
                }
            }
        }
        __syncthreads();
    }
#ifdef R8_FINISH
    __shared__ int scratch[512];
#endif
#ifdef R8_APPEND
    unsigned lane=t&63;
    for (int chunk=t&~63;chunk<len;chunk+=256) {
        int j=chunk+lane;
        bool take=j<len && key(values[base+j])>=prefix;
        auto mask=__ballot(take);
        unsigned head=0;
        if (!lane && mask) head=atomicAdd(&count,unsigned(__popcll(mask)));
        head=__shfl(head,0);
        if (take) {
            unsigned idx=head+__popcll(mask&((1ull<<lane)-1));
#else
    for (int j=t;j<len;j+=256) {
#ifdef R8_AOS
        int2 pair=reinterpret_cast<const int2*>(values)[base+j];
        if (key(__int_as_float(pair.x))>=prefix) {
#else
        if (key(values[base+j])>=prefix) {
#endif
            unsigned idx=atomicAdd(&count,1u);
#endif
            if (idx<512) {
#ifdef R8_UNDO
                int col=ids[base+j];
                out[r*512+idx]=col<span ? (col&4095)*stride+(col>>12) : col;
#elif defined(R8_AOS)
                out[r*512+idx]=pair.y;
#else
                out[r*512+idx]=ids[base+j];
#endif
#ifdef R8_FINISH
                scratch[idx]=ids[base+j];
#endif
            }
        }
    }
    __syncthreads();
#ifdef R8_FINISH
    if (count==512) sort_and_publish(map,r,t,scratch);
#endif
    if (!t && count!=512) {
        if (count<512) {
            atomicOr(status,16);
        } else {
            atomicOr(status,8);
            if constexpr (track) {
                int at=atomicAdd(status+1,1);
                status[2+at]=r;
            }
        }
    }
}

#ifdef R8_UNDO
extern "C" int r8_undo(const float* values,const int* ids,const int* lengths,
                        int* out,int* status,const int* start,const int* stop,
                        int rows,int cap,int stride,hipStream_t s) {
    if (rows<=0 || rows>4096 || cap<512 || stride<2 || stride>64) return -1;
    select512<true><<<rows,256,0,s>>>(values,ids,lengths,out,status,cap,start,stop,stride);
    return hipGetLastError();
}
#elif defined(R8_FINISH)
extern "C" int r8_finish(const float* v,const int* ids,const int* counts,
                         int* out,int* status,const void* slots,int* pages,int* raw,
                         int rows,int cap,int bytes,int ps,int rs,hipStream_t s) {
    if (rows<=0 || cap<512 || !slots || !pages || (bytes!=4 && bytes!=8) ||
        ps<512 || (raw && rs<512)) return -1;
    Mapping map{slots,pages,raw,bytes,ps,rs};
    select512<true><<<rows,256,0,s>>>(v,ids,counts,out,status,cap,map);
    return hipGetLastError();
}
#else
extern "C" int r7_select(const float* v,const int* ids,const int* counts,
                         int* out,int* status,int rows,int cap,hipStream_t s) {
    if (rows<=0 || cap<512) return -1;
    select512<false><<<rows,256,0,s>>>(v,ids,counts,out,status,cap);
    return hipGetLastError();
}

extern "C" int r7_track(const float* v,const int* ids,const int* counts,
                        int* out,int* status,int rows,int cap,hipStream_t s) {
    if (rows<=0 || cap<512) return -1;
    select512<true><<<rows,256,0,s>>>(v,ids,counts,out,status,cap);
    return hipGetLastError();
}
#endif

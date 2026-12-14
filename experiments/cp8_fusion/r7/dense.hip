// SPDX-License-Identifier: Apache-2.0
#include <hip/hip_runtime.h>
#include <cstdint>

// Consume the logits once, then refine a radix threshold from register keys.
// Each 64-lane wave uses a separate histogram to spread shared-memory atomics.
template<int N,int Threads>
__global__ __launch_bounds__(Threads)
void resident(const float* src,const int* length,const int* offsets,
              int* chosen,int* status) {
    constexpr int Waves=Threads/64, K=N/Threads;
    int r=blockIdx.x,t=threadIdx.x,w=t/64,lane=t%64;
    int len=length[r];
    if (len<0 || len>N || offsets[r]!=0) {
        if (!t) atomicOr(status,4);
        return;
    }
    if (len<512) {
        if (!t) {
            int i=atomicAdd(status+1,1);
            status[2+i]=r;
            atomicOr(status,8);
        }
        return;
    }
    __shared__ unsigned hist[Waves][256], shared[Waves], prefix, left, used;
    if (!t) {prefix=0; left=512; used=0;}
    unsigned regs[K];
    unsigned bad=0;
    #pragma unroll
    for (int j=0;j<K;++j) {
        int col=t+j*Threads;
        float x=src[r*N+col];
        unsigned bits=__float_as_uint(x==0.f ? 0.f : x);
        bad|=(col<len && (bits&0x7f800000u)==0x7f800000u);
        regs[j]=col<len ? bits^((bits>>31)?~0u:0x80000000u) : 0u;
    }
    if (__any(bad) && lane==0) atomicOr(status,1);
    __syncthreads();
    #pragma unroll 1
    for (int shift=24;shift>=0;shift-=8) {
        unsigned higher=shift==24 ? 0u : ~0u<<(shift+8);
        unsigned p=prefix;
        #pragma unroll
        for (int i=0;i<4;++i) hist[w][lane+64*i]=0;
        __syncthreads();
        #pragma unroll
        for (int j=0;j<K;++j) {
            unsigned v=regs[j];
            if ((v&higher)==p && v!=0)
                atomicAdd(hist[w]+((v>>shift)&255u),1u);
        }
        __syncthreads();
        unsigned sum=0;
        if (t<256) {
            #pragma unroll
            for (int u=0;u<Waves;++u) sum+=hist[u][255-t];
        }
        unsigned total=sum;
        #pragma unroll
        for (int s=1;s<64;s*=2) {
            unsigned v=__shfl_up(total,s);
            if (lane>=s) total+=v;
        }
        if (lane==63) shared[w]=total;
        unsigned need=left;
        __syncthreads();
        if (t<256) {
            #pragma unroll
            for (int j=0;j<3;++j) if (j<w) total+=shared[j];
            if (total>=need && total-sum<need) {
                prefix=p|(unsigned(255-t)<<shift);
                left=need-(total-sum);
            }
        }
        __syncthreads();
    }
    unsigned target=prefix;
    #pragma unroll
    for (int j=0;j<K;++j) {
        unsigned long long bits=__ballot(regs[j]>=target);
        if (bits) {
            unsigned begin=0;
            if (!lane) begin=atomicAdd(&used,unsigned(__popcll(bits)));
            begin=__shfl(begin,0);
            unsigned pos=begin+__popcll(bits&((1ull<<lane)-1));
            if (regs[j]>=target && pos<512) chosen[r*512+pos]=t+j*Threads;
        }
    }
    __syncthreads();
    if (!t) {
        if (used<512) atomicOr(status,16);
        if (used>512) {
            int i=atomicAdd(status+1,1);
            status[2+i]=r;
            atomicOr(status,8);
        }
    }
    return;
}

extern "C" int r7_dense(const float* logits,const int* lengths,const int* starts,
                         int* out,int* status,int m,int n,int threads,hipStream_t s) {
    if (m<1 || m>4096 || (threads!=512 && threads!=1024)) return -1;
    #define RUN(W,T) resident<W,T><<<m,T,0,s>>>(logits,lengths,starts,out,status)
    if (threads==1024) {
        if (n==65536) {RUN(65536,1024);}
        else if (n==32768) {RUN(32768,1024);}
        else if (n==16384) {RUN(16384,1024);}
        else if (n==8192) {RUN(8192,1024);}
        else return -2;
    } else {
        if (n==32768) {RUN(32768,512);}
        else if (n==16384) {RUN(16384,512);}
        else if (n==8192) {RUN(8192,512);}
        else return -2;
    }
    #undef RUN
    return hipGetLastError();
}

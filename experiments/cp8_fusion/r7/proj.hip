// SPDX-License-Identifier: Apache-2.0
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>

using i2 = int __attribute__((ext_vector_type(2)));
using i4 = int __attribute__((ext_vector_type(4)));

#ifdef R7_DIRECT
using desc = unsigned __attribute__((ext_vector_type(4)));
static __device__ __forceinline__ desc resource(const i4* base) {
    uintptr_t p=reinterpret_cast<uintptr_t>(base);
    return desc{unsigned(__builtin_amdgcn_readfirstlane(unsigned(p))),
                unsigned(__builtin_amdgcn_readfirstlane(unsigned(p>>32))),0x80000000u,0x20000u};
}
#endif

template<int BM, int BN, int WM, int WN, bool QB, bool Double, int Layout>
struct Tile {
    static constexpr int G = QB ? 1 : 8;
    static constexpr int K = QB ? 1280 : 4096;
    static constexpr int N = QB ? 32768 : 8192;
    static constexpr int NT = 64 * (BM/WM) * (BN/WN);
    static constexpr int Rows = BM + BN;
#ifdef R7_WIDE
    static constexpr int C = 8;
#else
    static constexpr int C = 4;
#endif
    static constexpr int Count = Rows * C / NT;
    static_assert(Rows * C % NT == 0 && BN <= 512 && 512 % BN == 0);
    static constexpr int RM = WM / 16;
    static constexpr int RN = WN / 16;
    struct Cache { i4 panel[Double ? 2 : 1][Rows*C]; };
    struct Loads { i4 v[Count]; };

#ifdef R7_DIRECT
    static __device__ __forceinline__ void issue(i4* ptr,desc a,desc b,int m0,int n0,
                                                  int m,int column) {
        static_assert(Double && BM*C%NT==0 && BN*C%NT==0);
        const int lane=threadIdx.x&63;
        const int wave=__builtin_amdgcn_readfirstlane(threadIdx.x/64);
        #pragma unroll
        for (int i=0;i<Count;++i) {
            int id=i*NT+wave*64+lane;
            int row=id/C;
            int chunk=(lane&(C-1))^((row&(C/2-1))*2);
            if constexpr (C==4) chunk=(lane&3)^(row&2);
            int v;
            desc rs;
            if (i*NT<BM*C) {
                rs=a;
                v=(m0+row<m ? ((m0+row)*G+(QB ? 0 : n0/1024))*K+16*chunk : -1);
            } else {
                rs=b;
                v=(n0+row-BM)*K+16*chunk;
            }
            int off=__builtin_amdgcn_readfirstlane(int(reinterpret_cast<uintptr_t>(ptr+i*NT+wave*64)));
            asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds"
                         :: "v"(v),"s"(off),"s"(rs),"s"(column) : "memory");
        }
    }
    static __device__ __forceinline__ void wait() {
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
    }
#endif

    static __device__ __forceinline__ int swizzle(int r, int j) {
        if constexpr (C==8) {
            if constexpr (Layout==2) return r*8 + (j^(r&7));
            if constexpr (Layout==3) return r*8 + (j^((r>>1)&7));
            return r*8 + (j^((r&3)*2));
        }
        if constexpr (Layout==1) return r*4 + (j^(r&2));
        if constexpr (Layout==2) return (r>>3)*32 + j*8 + (r&7);
        if constexpr (Layout==3) return r*4 + (j^((r>>1)&3));
        return r*4 + (j ^ ((r>>2)&3));
    }
    static __device__ __forceinline__ Loads fetch(const i4* a, const i4* w,
                                                  int m0, int n0, int m, int k0) {
        Loads x;
        #pragma unroll
        for (int i=0; i<Count; ++i) {
            int id = i*NT + threadIdx.x, r = id/C, j = id%C;
            int row = ((m0+r < m ? m0+r : 0)*G + (QB ? 0 : n0/1024));
            if (r<BM) x.v[i] = a[row*(K/16)+k0+j];
            else x.v[i] = w[(n0+r-BM)*(K/16)+k0+j];
        }
        return x;
    }
    static __device__ __forceinline__ void put(i4* buf, Loads x) {
        #pragma unroll
        for (int i=0; i<Count; ++i) {
            int id = i*NT + threadIdx.x;
            buf[swizzle(id/C,id%C)] = x.v[i];
        }
    }
};

template<int BM, int BN, int WM, int WN, bool QB, bool Double, int Layout=0>
__global__ __launch_bounds__(64*(BM/WM)*(BN/WN))
void projection(const i4* __restrict__ a, const i4* __restrict__ w,
                           const float* __restrict__ sa, const float* __restrict__ sw,
                           hip_bfloat16* __restrict__ out, const int64_t* pos,
                           const float* freq, int m, int schedule) {
    using T = Tile<BM,BN,WM,WN,QB,Double,Layout>;
    constexpr int RM = T::RM, RN = T::RN;
    int wave = threadIdx.x/64, lane = threadIdx.x%64;
    int m0 = blockIdx.x*BM, n0 = blockIdx.y*BN;
    if (schedule) {
        const int pid=blockIdx.x+blockIdx.y*gridDim.x;
        const int cols=T::N/BN;
        const int group=schedule==1 ? 1 : 4;
        const int first=pid/(group*cols)*group;
        const int count=min(group,int(gridDim.x)-first);
        m0=(first+(pid-first*cols)%count)*BM;
        n0=(pid-first*cols)/count*BN;
    }
    int mr = (wave/(BN/WN))*WM, nr = (wave%(BN/WN))*WN;
    __shared__ __align__(1024) typename T::Cache sm;
    i4 acc[RM][RN] = {};
#ifdef R7_DIRECT
    const desc ar=resource(a), br=resource(w);
    T::issue(sm.panel[0],ar,br,m0,n0,m,0);
    T::wait();
#else
    T::put(sm.panel[0],T::fetch(a,w,m0,n0,m,0));
    __syncthreads();
#endif
    constexpr int Steps = T::K/(16*T::C);
    #pragma unroll 2
    for (int kk=0; kk<Steps; ++kk) {
        int stage = Double ? kk&1 : 0;
        const i4* buf = sm.panel[stage];
#ifdef R7_DIRECT
        if (kk+1<Steps)
            T::issue(sm.panel[stage^1],ar,br,m0,n0,m,(kk+1)*16*T::C);
#else
        typename T::Loads next;
        if (kk+1<Steps) next=T::fetch(a,w,m0,n0,m,T::C*(kk+1));
#endif
        #pragma unroll
        for (int sub=0;sub<T::C;sub+=4) {
        i4 lhs[RM], rhs[RN];
        #pragma unroll
        for (int i=0;i<RM;++i)
            lhs[i]=buf[T::swizzle(mr+16*i+lane%16,sub+lane/16)];
        #pragma unroll
        for (int j=0;j<RN;++j)
            rhs[j]=buf[T::swizzle(BM+nr+16*j+lane%16,sub+lane/16)];
        #pragma unroll
        for (int h=0;h<2;++h) {
            #pragma unroll
            for (int i=0;i<RM;++i) {
                #pragma unroll
                for (int j=0;j<RN;++j) {
                    i2 x=h?lhs[i].zw:lhs[i].xy;
                    i2 y=h?rhs[j].zw:rhs[j].xy;
                    asm("v_mmac_i32_16x16x32_i8 %0, %1, %2, %0"
                        : "+v"(acc[i][j]) : "v"(y),"v"(x));
                }
            }
#ifndef R7_DIRECT
            if (sub+4==T::C && h==0 && kk+1<Steps) {
                if constexpr (!Double) __syncthreads();
                T::put(sm.panel[Double ? stage^1 : 0],next);
            }
#endif
        }
#ifdef R7_DIRECT
        }
        if (kk+1<Steps) T::wait();
#else
        }
        if (kk+1<Steps) __syncthreads();
#endif
    }
    #pragma unroll
    for (int i=0;i<RM;++i) {
        #pragma unroll
        for (int u=0;u<4;++u) {
            int r = m0+mr+16*i+lane/16+4*u;
            if (r>=m) continue;
            float sx = sa[r*T::G+(QB ? 0 : n0/1024)];
            #pragma unroll
            for (int j=0;j<RN;++j) {
                int col = n0+nr+j*16+lane%16;
                float dot = float(acc[i][j][u]);
                hip_bfloat16 y(QB ? dot*(sx*sw[col]) : (dot*sx)*sw[col]);
                if constexpr (QB) {
                    if ((col&511)>=448) {
                        const float* p = freq + pos[r]*64 + (col&62);
                        float x = float(y);
                        float other = __shfl_xor(x,1);
                        float s = (col&1) ? other*p[1] : -other*p[1];
                        y=hip_bfloat16(fmaf(x,p[0],s));
                    }
                }
                out[r*T::N + col] = y;
            }
        }
    }
    return;
}

template<bool QB>
static int dispatch(const i4* a, const i4* w, const float* sa, const float* sw,
                    hip_bfloat16* out, const int64_t* pos, const float* freq,
                    int m, int config, hipStream_t stream) {
    constexpr int n=QB?32768:8192;
    #define SWZ(I,M,N,X,Y,D,L) case I: \
        projection<M,N,X,Y,QB,D,L><<<dim3((m+M-1)/M,n/N),64*(M/X)*(N/Y),0,stream>>>( \
            a,w,sa,sw,out,pos,freq,m,config/10); break
    #define TILE(I,M,N,X,Y,D) SWZ(I,M,N,X,Y,D,0)
    switch (config%10) {
#ifdef R7_DIRECT
        SWZ(0,128,128,64,64,true,1);
        SWZ(1,128,128,32,64,true,1);
        SWZ(2,128,128,64,32,true,1);
#ifdef R7_WIDE
        SWZ(3,64,128,32,64,true,1);
        SWZ(4,128,64,64,32,true,1);
#else
        SWZ(3,128,256,64,64,true,1);
        SWZ(4,256,128,64,64,true,1);
#endif
        SWZ(5,64,128,32,64,true,1);
        SWZ(6,128,64,64,32,true,1);
#elif defined(R7_SWZ)
        SWZ(0,128,128,64,64,true,1);
        SWZ(1,128,128,64,64,false,1);
        SWZ(2,128,128,32,64,false,1);
        SWZ(3,128,128,64,64,false,2);
        SWZ(4,128,128,64,64,false,3);
        SWZ(5,64,128,32,64,true,1);
        SWZ(6,128,64,64,32,true,1);
#else
        TILE(0,128,128,64,64,true);
        TILE(1,128,128,64,64,false);
        TILE(2,128,128,32,64,true);
        TILE(3,128,256,64,64,true);
        TILE(4,256,128,64,64,true);
#endif
        default: return -1;
    }
    #undef TILE
    #undef SWZ
    return hipGetLastError();
}

extern "C" int cp8_projection(const i4* a,const i4* w,const float* sa,const float* sw,
                              hip_bfloat16* out,const int64_t* pos,const float* freq,
                              int m,int qb,int config,hipStream_t stream) {
    if (m<1 || m>4096 || (qb && (!pos || !freq))) return -2;
    return (qb ? dispatch<true> : dispatch<false>)(a,w,sa,sw,out,pos,freq,m,config,stream);
}

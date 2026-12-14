// SPDX-License-Identifier: Apache-2.0
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>

using i2 = int __attribute__((ext_vector_type(2)));
using i4 = int __attribute__((ext_vector_type(4)));

template<int BM, int BN, int WM, int WN, bool QB, bool Double>
struct Tile {
    static constexpr int G = QB ? 1 : 8;
    static constexpr int K = QB ? 1280 : 4096;
    static constexpr int N = QB ? 32768 : 8192;
    static constexpr int NT = 64 * (BM/WM) * (BN/WN);
    static constexpr int Rows = BM + BN;
    static constexpr int Count = Rows * 4 / NT;
    static_assert(Rows * 4 % NT == 0 && BN <= 512 && 512 % BN == 0);
    static constexpr int RM = WM / 16;
    static constexpr int RN = WN / 16;
    struct Cache { i4 panel[Double ? 2 : 1][Rows*4]; };
    struct Loads { i4 v[Count]; };

    static __device__ __forceinline__ int swizzle(int r, int j) {
        return r*4 + (j ^ ((r>>2)&3));
    }
    static __device__ __forceinline__ Loads fetch(const i4* a, const i4* w,
                                                  int m0, int n0, int m, int k0) {
        Loads x;
        #pragma unroll
        for (int i=0; i<Count; ++i) {
            int id = i*NT + threadIdx.x, r = id/4, j = id%4;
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
            buf[swizzle(id/4,id%4)] = x.v[i];
        }
    }
};

template<int BM, int BN, int WM, int WN, bool QB, bool Double>
__global__ __launch_bounds__(64*(BM/WM)*(BN/WN))
void projection(const i4* __restrict__ a, const i4* __restrict__ w,
                           const float* __restrict__ sa, const float* __restrict__ sw,
                           hip_bfloat16* __restrict__ out, const int64_t* pos,
                           const float* freq, int m) {
    using T = Tile<BM,BN,WM,WN,QB,Double>;
    constexpr int RM = T::RM, RN = T::RN;
    int wave = threadIdx.x/64, lane = threadIdx.x%64;
    int m0 = blockIdx.x*BM, n0 = blockIdx.y*BN;
    int mr = (wave/(BN/WN))*WM, nr = (wave%(BN/WN))*WN;
    __shared__ typename T::Cache sm;
    i4 acc[RM][RN] = {};
    T::put(sm.panel[0],T::fetch(a,w,m0,n0,m,0));
    __syncthreads();
    #pragma unroll 2
    for (int kk=0; kk<T::K/64; ++kk) {
        int stage = Double ? kk&1 : 0;
        const i4* buf = sm.panel[stage];
        typename T::Loads next;
        if (kk+1<T::K/64) next=T::fetch(a,w,m0,n0,m,4*(kk+1));
        i4 lhs[RM], rhs[RN];
        #pragma unroll
        for (int i=0;i<RM;++i)
            lhs[i]=buf[T::swizzle(mr+16*i+lane%16,lane/16)];
        #pragma unroll
        for (int j=0;j<RN;++j)
            rhs[j]=buf[T::swizzle(BM+nr+16*j+lane%16,lane/16)];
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
            if (h==0 && kk+1<T::K/64) {
                if constexpr (!Double) __syncthreads();
                T::put(sm.panel[Double ? stage^1 : 0],next);
            }
        }
        if (kk+1<T::K/64) __syncthreads();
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
    #define TILE(I,M,N,X,Y,D) case I: \
        projection<M,N,X,Y,QB,D><<<dim3((m+M-1)/M,n/N),64*(M/X)*(N/Y),0,stream>>>( \
            a,w,sa,sw,out,pos,freq,m); break
    switch (config) {
        TILE(0,128,128,64,64,true);
        TILE(1,128,128,64,64,false);
        TILE(2,128,128,32,64,true);
        TILE(3,128,256,64,64,true);
        TILE(4,256,128,64,64,true);
        default: return -1;
    }
    #undef TILE
    return hipGetLastError();
}

extern "C" int cp8_projection(const i4* a,const i4* w,const float* sa,const float* sw,
                              hip_bfloat16* out,const int64_t* pos,const float* freq,
                              int m,int qb,int config,hipStream_t stream) {
    if (m<1 || m>4096 || (qb && (!pos || !freq))) return -2;
    return (qb ? dispatch<true> : dispatch<false>)(a,w,sa,sw,out,pos,freq,m,config,stream);
}

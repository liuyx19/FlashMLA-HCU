// SPDX-License-Identifier: Apache-2.0
// Probe a regular LDS and VGPR layout. Only whole, unshifted score tiles.
#include <hip/hip_runtime.h>
#include <cstdint>
using U4=unsigned __attribute__((ext_vector_type(4)));
using U2=unsigned __attribute__((ext_vector_type(2)));
using F4=float __attribute__((ext_vector_type(4)));
constexpr int waves=R8_PANEL_WAVES, block_n=waves*32;
static_assert(waves==4 || waves==8);

template<bool Keys>
__global__ void reformat(const U4 *q,const unsigned *k,const unsigned *sf,const float *wt,U4 *out,float *w) {
    const int i=blockIdx.x*256+threadIdx.x;
    const int group=i/512, d=i%512;
    const int row=(d/64%2)*16+(d%16), f=d/128, sub=(d/16)%4;
    U4 value;
    if constexpr(Keys) {
        int r=group*32+row;
        unsigned bits=k[r*16+f*4+sub];
        unsigned exp=sf[r]>>(8*f)&255;
        int s=int(exp)-128;
        #pragma unroll
        for(int p=0;p<4;++p) {
            unsigned pair=0;
            #pragma unroll
            for(int j=0;j<2;++j) {
                unsigned u=bits>>(8*p+4*j)&15, a=u&7;
                int mag=a<4?a:(a<6?(a-2)*2:(a-4)*4);
                float v=ldexpf(float(mag),s);
                pair|=((__float_as_uint(v)>>16)|((u&8)<<12))<<(16*j);
            }
            value[p]=pair;
        }
    } else {
        int r=(group/32)*32+row, h=group%32;
        value=q[(r*32+h)*16+f*4+sub];
        if(!f && !sub) w[group*32+row]=wt[r*32+h];
    }
    out[i]=value;
    return;
}

__device__ __forceinline__ F4 mma(U2 a,U2 b,F4 x) {
#if defined(R8_PANEL_BUILTIN) && defined(__HIP_DEVICE_COMPILE__)
    using B=short __attribute__((ext_vector_type(4)));
    return __builtin_amdgcn_mmac_f32_16x16x16bf16(__builtin_bit_cast(B,a),__builtin_bit_cast(B,b),x);
#else
    asm volatile("v_mmac_f32_16x16x16_bf16 %0, %1, %2, %0":"+v"(x):"v"(a),"v"(b));
    return x;
#endif
}

__global__ __launch_bounds__(waves*64) void panels(
    const U4 * __restrict__ q,const U4 * __restrict__ k,const float * __restrict__ weights,
    const int * __restrict__ end,float * __restrict__ out,int m,int n,int splits) {
    const int wave=threadIdx.x/64,lane=threadIdx.x%64;
    const int col=(blockIdx.x%(n/block_n))*block_n+wave*32;
    U4 key[4][2];
    #pragma unroll
    for(int i=0;i<8;++i) key[i/2][i%2]=k[col*16+i*64+lane];
    __shared__ U4 qstage[2][512];
    for(int r=blockIdx.x/(n/block_n);r<m/32;r+=splits) {
        int row=r*32+(lane&15);
        uintptr_t ptr=uintptr_t(q+r*16384);
        U4 desc={unsigned(ptr),unsigned(ptr>>32),0x40000u,0x20000u};
        int loc=__builtin_amdgcn_readfirstlane(int(uintptr_t(qstage))+wave*1024);
        auto load=[&](int head) {
            int at=loc+(head&1)*8192;
            #pragma unroll
            for(int j=0;j<8/waves;++j) {
                asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen offset:0 lds"
                 :: "v"(threadIdx.x*16),"s"(at+j*4096),"s"(desc),"s"(head*8192+j*4096):"memory");
            }
        };
        auto tap=[&](int h,int d) {
            return weights[r*1024+h*32+(lane&15)+16*d];
        };
        F4 sums[2][2]={};
#ifdef R8_PANEL_PIPE
        float held[2]={tap(0,0),tap(0,1)};
#endif
        load(0);
        asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier":::"memory");
#ifdef R8_PANEL_DELAY
        F4 last[2][2]={};
        float prev[2]={};
#endif
        auto update=[&](F4 (&acc)[2][2],float (&wt)[2]) {
            #pragma unroll
            for(int i=0;i<4;++i) {
                #pragma unroll
                for(int j=0;j<4;++j)
                    sums[i/2][i%2][j]=fmaf(fmaxf(acc[i/2][i%2][j],0.f),wt[i/2],sums[i/2][i%2][j]);
            }
        };
#ifdef R8_PANEL_PIPE
        #pragma unroll 2
#else
        #pragma unroll 1
#endif
        for(int h=0;h<32;++h) {
            F4 dot[2][2]={};
#ifdef R8_PANEL_PIPE
            float wt[2]={held[0],held[1]};
            if(h<31) {
                held[0]=tap(h+1,0);
                held[1]=tap(h+1,1);
            }
#else
            float wt[2]={tap(h,0),tap(h,1)};
#endif
            if(h<31) load(h+1);
            #pragma unroll
            for(int t=0;t<4;++t) {
                U4 a[2]={qstage[h&1][t*128+lane],qstage[h&1][t*128+lane+64]};
                #pragma unroll
                for(int f=0;f<2;++f) {
                    #pragma unroll
                    for(int i=0;i<4;++i) {
                        auto u=a[i/2],v=key[t][i%2];
                        dot[i/2][i%2]=mma(U2{u[2*f],u[2*f+1]},U2{v[2*f],v[2*f+1]},dot[i/2][i%2]);
                    }
                }
#ifdef R8_PANEL_DELAY
                if(!t) update(last,prev);
#endif
            }
#ifdef R8_PANEL_DELAY
            #pragma unroll
            for(int i=0;i<4;++i) last[i/2][i%2]=dot[i/2][i%2];
            prev[0]=wt[0]; prev[1]=wt[1];
#else
            update(dot,wt);
#endif
            asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier":::"memory");
        }
#ifdef R8_PANEL_DELAY
        update(last,prev);
#endif
#ifdef R8_PANEL_PROBE
        // Benchmark only. Consume all tile results and emit one value per lane.
        float check=0.f;
        #pragma unroll
        for(int i=0;i<4;++i) {
            #pragma unroll
            for(int j=0;j<4;++j) check+=sums[i/2][i%2][j];
        }
        out[(size_t(r)*(n/32)+col/32)*64+lane]=check;
#else
        #pragma unroll
        for(int i=0;i<4;++i) {
            int y=row+i/2*16;
            #pragma unroll
            for(int j=0;j<4;++j) {
                int x=col+i%2*16+lane/16+j*4;
                out[size_t(y)*n+x]=x<end[y]?sums[i/2][i%2][j]:-INFINITY;
            }
        }
#endif
    }
    return;
}

extern "C" int r8_panels(const U4 *q,const unsigned *k,const unsigned *sf,const float *w,
                         U4 *a,U4 *b,float *wt,int m,int n,hipStream_t stream) {
    if(m<=0 || m%32 || n<=0 || n%block_n) return -1;
    reformat<false><<<m*2,256,0,stream>>>(q,nullptr,nullptr,w,a,wt);
    reformat<true><<<n/16,256,0,stream>>>(nullptr,k,sf,nullptr,b,nullptr);
    return hipGetLastError();
}

extern "C" int r8_panel_score(const U4 *a,const U4 *b,const float *wt,const int *end,float *out,
                              int m,int n,int splits,hipStream_t stream) {
    if(m<=0 || m%32 || n<=0 || n%block_n || splits<1 || splits>m/32) return -1;
    panels<<<splits*(n/block_n),waves*64,0,stream>>>(a,b,wt,end,out,m,n,splits);
    return hipGetLastError();
}

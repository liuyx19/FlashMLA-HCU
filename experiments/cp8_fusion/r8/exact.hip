// SPDX-License-Identifier: Apache-2.0
// A guarded, lossless integer representation for 128-wide FP4-rounded dots.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <climits>
#include <type_traits>
using I2=int __attribute__((ext_vector_type(2)));
using I4=int __attribute__((ext_vector_type(4)));
using F4=float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float pow2(int e) { return __uint_as_float(unsigned(e+127)<<23); }

template<bool Keys>
__global__ void encode(const uint16_t *q,const float *weights,const uint8_t *k,const int *sf,
                       int8_t *packed,int8_t *rem,float *factor,int *bits,int *invalid,int m) {
    // A 16-lane group owns 128 scalars. Consecutive octets feed one MMAC.
    int lane=threadIdx.x&15, i=(blockIdx.x*blockDim.x+threadIdx.x)/16;
    if (i>=m) return;
    float v[8],peak=0.f;
    int reject=0;
    if constexpr (Keys) {
        unsigned word=reinterpret_cast<const unsigned*>(k)[16*i+lane];
        int e=((unsigned(sf[i])>>(8*(lane/4)))&255)-127;
        if (e< -26 || e>26) reject=1;
        float scale=pow2(max(-26,min(26,e))-1);
        #pragma unroll
        for (int j=0;j<8;++j) {
            unsigned nib=(word>>(4*j))&15, a=nib&7;
            int mag=a<4?a:(a<6?(a-2)*2:(a-4)*4);
            v[j]=float((nib&8)?-mag:mag)*scale;
            peak=fmaxf(peak,fabsf(v[j]));
        }
    } else {
        auto data=reinterpret_cast<const I4*>(q)[16*i+lane];
        #pragma unroll
        for (int j=0;j<8;++j) {
            unsigned raw=(unsigned(data[j/2])>>(16*(j&1)))&65535;
            v[j]=__uint_as_float(raw<<16);
            reject |= !isfinite(v[j]) || ((raw&32767) && (raw&32640)==0);
            peak=fmaxf(peak,fabsf(v[j]));
        }
    }
    #pragma unroll
    for (int d=1;d<16;d*=2) peak=fmaxf(peak,__shfl_xor(peak,d,16));
    int e=peak==0 ? 0 : int(__float_as_uint(peak)>>23)-127;
    reject |= (e< -28 || e>28);
    int shift=min(28,max(e,-28))-6;
    float scale=pow2(shift),inv=pow2(-shift);
    unsigned hi[2]={},lo[2]={};
    #pragma unroll
    for (int j=0;j<8;++j) {
        float y=v[j]*inv;
        float a=nearbyintf(y);
        float b=Keys ? 0.f : nearbyintf((y-a)*8.f);
        reject |= !(fabsf(a)<=127 && fabsf(b)<=4 && (a+b*0.125f)*scale==v[j]);
        hi[j/4]|=unsigned(int(fminf(127.f,fmaxf(-127.f,a)))&255)<<(8*(j%4));
        lo[j/4]|=unsigned(int(fminf(4.f,fmaxf(-4.f,b)))&255)<<(8*(j%4));
    }
    int row=Keys?i:i/32, h=Keys?0:i%32;
    int base=Keys?(row/32)*512:((row/32)*32+h)*512;
    int at=base+((lane/4)*2+((row>>4)&1))*64+(lane%4)*16+(row&15);
    reinterpret_cast<I2*>(packed)[at]=I2{int(hi[0]),int(hi[1])};
    if constexpr (Keys) {
        if (!lane) factor[i]=scale;
    } else {
        reinterpret_cast<I2*>(rem)[at]=I2{int(lo[0]),int(lo[1])};
        if (lo[0]||lo[1]) atomicOr(bits+row/32,1u<<h);
#ifdef R8_BUCKET
        if (lo[0]||lo[1]) atomicOr(bits+m/1024+row,1u<<h);
#endif
        if (!lane) {
            float w=weights[i];
            unsigned mag=__float_as_uint(w)&0x7fffffff;
            reject |= (mag && (mag<__float_as_uint(0x1p-30f)||mag>__float_as_uint(16.f)));
            factor[(row/32*32+h)*32+(row&31)]=w*scale;
        }
    }
    if (__any(reject) && !(threadIdx.x&63)) atomicOr(invalid,64);
    return;
}

#ifndef R8_COLUMN_TILES
#define R8_COLUMN_TILES 2
#endif
#ifndef R8_INT_WAVES
#define R8_INT_WAVES 4
#endif
constexpr int cols=R8_COLUMN_TILES, waves=R8_INT_WAVES;
constexpr int cta_n=waves*cols*16, threads=waves*64;
static_assert((cols==2 || cols==4) && (waves==4 || waves==8));

__device__ __forceinline__ void dot32(const I2 *a, const I2 (&b)[4*cols], I4 (&dot)[2][cols]) {
    int lane=threadIdx.x%64;
    #pragma unroll
    for (int f=0;f<4;++f) {
        I2 reg[2]={a[128*f+lane],a[128*f+lane+64]};
        #pragma unroll
        for (int j=0;j<cols;++j) {
            #pragma unroll
            for (int i=0;i<2;++i) {
#if defined(R8_INTRINSIC) && defined(__HIP_DEVICE_COMPILE__)
                dot[i][j]=__builtin_amdgcn_mmac_i32_16x16x32i8(
                    __builtin_bit_cast(long,reg[i]),__builtin_bit_cast(long,b[cols*f+j]),dot[i][j]);
#else
                asm volatile("v_mmac_i32_16x16x32_i8 %0, %1, %2, %3"
                  : "=&v"(dot[i][j]) : "v"(reg[i]), "v"(b[cols*f+j]),"v"(dot[i][j]));
#endif
            }
        }
    }
    return;
}

__global__ __launch_bounds__(threads) void exact_kernel(
    const I2* __restrict__ q, const I2* __restrict__ low, const I2* __restrict__ k,
    const float* __restrict__ w, const float* __restrict__ scale,const int* __restrict__ bits,
    const int* __restrict__ end, float* __restrict__ out,int m,int n,int splits,
    const int *original=nullptr) {
    int block=blockIdx.x%(n/cta_n);
    int lane=threadIdx.x&63, wave=threadIdx.x/64;
    int col=cta_n*block+wave*cols*16;
    I2 b[4*cols];
    #pragma unroll
    for (int j=0;j<4*cols;++j)
        b[j]=k[col*16+512*((j%cols)/2)+64*(j/cols*2+j%2)+lane];
#ifndef R8_HEADS
#define R8_HEADS 1
#endif
    constexpr int group=R8_HEADS, slots=2*group;
    static_assert(group==1 || group==2 || group==4);
    __shared__ I2 shared[slots][512];
    for (int tile=blockIdx.x/(n/cta_n); tile<m/32;tile+=splits) {
        unsigned mask=unsigned(bits[tile]);
        int row=tile*32+(lane&15);
        F4 sum[2][cols]={};
        const float *wt=w+tile*1024+(lane&15);
        const I2 *input=q+tile*16384;
        const I2 *rem=low+tile*16384;
#ifdef R8_D2L
        using U4=unsigned __attribute__((ext_vector_type(4)));
        uintptr_t ptr=uintptr_t(input);
        U4 desc={unsigned(ptr),unsigned(ptr>>32),0x80000000u,0x20000u};
        int loc=__builtin_amdgcn_readfirstlane(int(uintptr_t(shared))+wave*(4096/waves));
#endif
        auto issue=[&](int head) {
#ifdef R8_D2L
            int dst=loc+(head%slots)*4096;
            asm volatile("s_mov_b32 m0, %1\n\t"
#if R8_INT_WAVES == 8
                         "buffer_load_dwordx2 %0, %2, %3 offen offset:0 lds"
#else
                         "buffer_load_dwordx4 %0, %2, %3 offen offset:0 lds"
#endif
                         :: "v"(threadIdx.x*(4096/threads)),"s"(dst),"s"(desc),"s"(head*4096)
                         : "memory");
#else
            using Load=std::conditional_t<waves==8,I2,I4>;
            reinterpret_cast<Load*>(shared[head&1])[threadIdx.x]=
                reinterpret_cast<const Load*>(input+head*512)[threadIdx.x];
#endif
        };
        #pragma unroll
        for(int i=0;i<group;++i) issue(i);
#ifdef R8_LOOK
        float ahead[group][2];
        #pragma unroll
        for (int i=0;i<group;++i) {
            ahead[i][0]=wt[i*32];
            ahead[i][1]=wt[i*32+16];
        }
#endif
#ifdef R8_D2L
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
        __syncthreads();
        auto update = [&](const I4 (&dot)[2][cols],const float (&weights)[2]) {
            #pragma unroll
            for (int i=0;i<2;i++) {
                #pragma unroll
                for (int j=0;j<cols;j++) {
                    #pragma unroll
                    for (int r=0;r<4;r++)
                        sum[i][j][r]=fmaf(float(max(0,dot[i][j][r])),weights[i],sum[i][j][r]);
                }
            }
        };
        auto compute = [&](auto active) {
#ifdef R8_DELAY
        I4 prev[2][cols]={};
        float prior[2]={};
#endif
#ifndef R8_UNROLL
#define R8_UNROLL 1
#endif
        #pragma unroll R8_UNROLL
        for (int head=0;head<32;head+=group) {
            #pragma unroll
            for (int i=0;i<group;++i) {
            int h=head+i;
#ifdef R8_LOOK
            float weights[2]={ahead[i][0],ahead[i][1]};
            if(h+group<32) {
                ahead[i][0]=wt[(h+group)*32];
                ahead[i][1]=wt[(h+group)*32+16];
            }
#else
            float weights[2]={wt[h*32],wt[h*32+16]};
#endif
            if (h+group<32) issue(h+group);
            I4 dot[2][cols]={};
            dot32(shared[h%slots],b,dot);
#ifdef R8_DELAY
            update(prev,prior);
#endif
            if (decltype(active)::value && (mask&(1u<<h))) {
                I4 extra[2][cols]={};
                dot32(rem+h*512,b,extra);
                #pragma unroll
                for (int i=0;i<2;i++) {
                    #pragma unroll
                    for (int j=0;j<cols;j++) dot[i][j]=dot[i][j]*8+extra[i][j];
                    weights[i]*=0.125f;
                }
            }
#ifdef R8_DELAY
            #pragma unroll
            for (int i=0;i<2;i++) {
                prior[i]=weights[i];
                #pragma unroll
                for (int j=0;j<cols;j++) prev[i][j]=dot[i][j];
            }
#else
            update(dot,weights);
#endif
            }
#ifdef R8_D2L
            asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
#endif
            __syncthreads();
        }
#ifdef R8_DELAY
        update(prev,prior);
#endif
        };
#ifdef R8_ZERO
        if (!mask) compute(std::false_type{});
        else
#endif
            compute(std::true_type{});
        #pragma unroll
        for (int j=0;j<cols;j++) {
            #pragma unroll
            for (int r=0;r<4;r++) {
                int c=col+j*16+lane/16+r*4;
                #pragma unroll
                for (int i=0;i<2;i++) {
                    int y=original?original[row+i*16]:row+i*16;
                    out[size_t(y)*n+c]=c<end[y]?sum[i][j][r]*scale[c]:-INFINITY;
                }
            }
        }
    }
    return;
}

extern "C" int r8_encode(const uint16_t* q,const uint8_t* k,const int* sf,const float* w,
                         int8_t* a,int8_t* lo,int8_t* b,float* weight,float* scale,
                         int* bits,int* invalid,int m,int n,hipStream_t stream) {
    if (m<=0 || n<=0 || m%32 || n%128) return -1;
    auto rc=hipMemsetAsync(bits,0,(m/32
#ifdef R8_BUCKET
                         +m
#endif
                         )*4,stream);
    if (rc) return rc;
    encode<false><<<2*m,256,0,stream>>>(q,w,nullptr,nullptr,a,lo,weight,bits,invalid,m*32);
    encode<true><<<n/16,256,0,stream>>>(nullptr,nullptr,k,sf,b,nullptr,scale,bits,invalid,n);
    return hipGetLastError();
}

extern "C" int r8_exact(const I2* a,const I2* lo,const I2* k,const float* w,const float* scale,
                        const int* bits,const int* end,float* out,int m,int n,int splits,hipStream_t stream) {
    if (m<=0 || n<=0 || m%32 || n%cta_n || splits<1 || splits>m/32) return -1;
    exact_kernel<<<splits*(n/cta_n),threads,0,stream>>>(a,lo,k,w,scale,bits,end,out,m,n,splits);
    return hipGetLastError();
}

#ifdef R8_BUCKET
__global__ void shuffle_rows(const I2 *a,const I2 *rem,const float *weight,const int *bits,
                             I2 *new_q,I2 *new_r,float *new_w,int *flags,const int *rows) {
    int tile=blockIdx.x/32,h=blockIdx.x%32;
    int u=threadIdx.x;
    int prev=rows[tile*32+(u&31)];
    int prev_tile=prev/32;
    unsigned mask=unsigned(bits[prev]);
    if (u<32) {
        new_w[tile*1024+h*32+u]=weight[prev_tile*1024+h*32+prev%32];
        if (h==0 && mask) atomicOr(flags+tile,mask);
    }
    int z=threadIdx.x/32;
    int old_at=(prev_tile*32+h)*512+z/4*128+(prev%32)/16*64+(z%4)*16+(prev&15);
    int new_at=(tile*32+h)*512+z/4*128+(u%32)/16*64+(z%4)*16+(u&15);
    new_q[new_at]=a[old_at];
    new_r[new_at]=rem[old_at];
    new_q[new_at+256]=a[old_at+256];
    new_r[new_at+256]=rem[old_at+256];
    return;
}
extern "C" int r8_reorder(const I2 *a,const I2 *rem,const float *weight,const int *bits,
                           I2 *new_q,I2 *new_r,float *new_w,int *flags,const int *rows,
                           int m,hipStream_t stream) {
    auto rc=hipMemsetAsync(flags,0,m/32*4,stream);
    if (rc) return rc;
    shuffle_rows<<<m,256,0,stream>>>(a,rem,weight,bits,new_q,new_r,new_w,flags,rows);
    return hipGetLastError();
}

extern "C" int r8_sorted(const I2* a,const I2* lo,const I2* k,const float* w,const float* scale,
                         const int* bits,const int* end,float* out,const int* idx,
                         int m,int n,int splits,hipStream_t stream) {
    if (m<=0 || n<=0 || m%32 || n%cta_n || splits<1 || splits>m/32) return -1;
    exact_kernel<<<splits*(n/cta_n),threads,0,stream>>>(a,lo,k,w,scale,bits,end,out,m,n,splits,idx);
    return hipGetLastError();
}
#endif

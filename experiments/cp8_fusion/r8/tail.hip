// SPDX-License-Identifier: Apache-2.0
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <stdint.h>
using I2 = int __attribute__((ext_vector_type(2)));
using I4 = int __attribute__((ext_vector_type(4)));
#ifdef R8_OUTPUT_DESCRIPTOR
struct OutputArgs {
    const I2 *x,*w,*v;
    const float *sx,*sw,*sv;
    hip_bfloat16 *out;
};
#endif
#ifdef R8_INDIRECT
struct LiveWeights {
    const I2 *a,*b,*idx;
    const float *as,*bs,*is;
    const int64_t *pos;
    const float *freq;
};
#endif

template<int K, int N, int Waves, int Unroll, bool Rotate, bool Dual=false>
__global__ __launch_bounds__(Waves*64)
void tail_mm(const I2* __restrict__ x, const I2* __restrict__ w,
             const float* __restrict__ sx, const float* __restrict__ sw,
             hip_bfloat16* __restrict__ out, const int64_t* pos, const float* f, int m,
             const I2* kw=nullptr,const float* ksw=nullptr,hip_bfloat16* kz=nullptr) {
    constexpr int Groups = K==4096 ? 8 : 1;
    const int lane = threadIdx.x%64, wave = threadIdx.x/64;
#ifdef R8_OUTPUT_DESCRIPTOR
    if (sw==nullptr) {
        auto const* args=reinterpret_cast<const OutputArgs*>(w);
        if constexpr (K==4096) {
            x=args->x; w=args->w; sx=args->sx; sw=args->sw;
        } else if constexpr (K==8192) {
            w=args->v; sw=args->sv; out=args->out;
        }
    }
#endif
#ifdef R8_INDIRECT
    // Graph nodes use an address slot, overwritten on the launch stream.
    if (sw==nullptr) {
        const LiveWeights *live=reinterpret_cast<const LiveWeights*>(w);
        if constexpr (K==5120) {
            w=live->a; sw=live->as;
        } else {
            w=live->b; sw=live->bs;
            kw=live->idx; ksw=live->is;
            pos=live->pos; f=live->freq;
        }
    }
#endif
    const bool index=Dual && blockIdx.x>=N/16;
    const int c = blockIdx.x*16 + lane%16 - (index?N:0);
    if (index) { w=kw; sw=ksw; out=kz; }
    const int group = Groups==8 ? c/1024 : 0;
    const int row = (lane%16 < m) ? lane%16 : 0;
    constexpr int pitch = K/8;
    I4 sum = {};
    constexpr int span = pitch/(4*Waves);
    static_assert(K%(32*Waves)==0 && span%Unroll==0);
    x += (row*Groups+group)*pitch + wave*(pitch/Waves) + lane/16;
    w += c*pitch + wave*(pitch/Waves) + lane/16;
    // Issue independent K32 loads first. K tiles are contiguous within each wave.
    for (int base=0; base<span; base+=Unroll) {
        I2 a[Unroll], b[Unroll];
        #pragma unroll
        for (int r=0;r<Unroll;r++) {
            a[r] = x[(base+r)*4];
            b[r] = w[(base+r)*4];
        }
        #pragma unroll
        for (int r=0;r<Unroll;r++) {
#ifdef R8_INTRINSIC
            sum=__builtin_amdgcn_mmac_i32_16x16x32i8(
                __builtin_bit_cast(long,b[r]),__builtin_bit_cast(long,a[r]),sum);
#else
            asm("v_mmac_i32_16x16x32_i8 %0, %1, %2, %0"
                : "+v"(sum) : "v"(b[r]), "v"(a[r]));
#endif
        }
    }
    if constexpr (Waves>1) {
        __shared__ I4 partial[Waves-1][64];
        if (wave) partial[wave-1][lane]=sum;
        __syncthreads();
        if (wave) return;
        #pragma unroll
        for (int j=0;j<Waves-1;++j) sum+=partial[j][lane];
    }
    const float sc = sw[c];
    #pragma unroll
    for (int j=0;j<4;++j) {
        int r = lane/16 + j*4;
        if (r<m) {
            float scale = sx[r*Groups+group];
            hip_bfloat16 y(K==8192 ? float(sum[j])*(scale*sc) : (float(sum[j])*scale)*sc);
            if constexpr (Rotate) {
                if (!index && (c&511)>=448) {
                    const float* cs=f+pos[r]*64+(c&62);
                    float v=float(y);
                    float other=__shfl_xor(v,1);
                    y=hip_bfloat16(fmaf(v,cs[0],(c&1 ? other : -other)*cs[1]));
                }
            }
#ifdef R8_SPLIT
            if constexpr (K==5120 && N==1792)
                out[c<1280 ? r*1280+c : (m*1280+r*512+c-1280)]=y;
            else
#endif
                out[r*(index?4096:N)+c]=y;
        }
    }
    return;
}

template<int K, int N, bool Rotate>
int choose(const I2* x,const I2* w,const float* sx,const float* sw,
           hip_bfloat16* out,const int64_t* pos,const float* f,int m,int cfg,hipStream_t s) {
    #define TRY(C,W,U) case C: tail_mm<K,N,W,U,Rotate><<<N/16,W*64,0,s>>>(x,w,sx,sw,out,pos,f,m);break
    switch(cfg) {
        case 0:
            // Keep K=1280 off the one-wave schedule that failed last-row checks.
            if constexpr (K==1280)
                tail_mm<K,N,2,10,Rotate><<<N/16,128,0,s>>>(x,w,sx,sw,out,pos,f,m);
            else
                tail_mm<K,N,1,8,Rotate><<<N/16,64,0,s>>>(x,w,sx,sw,out,pos,f,m);
            break;
        TRY(1,2,4);
        TRY(2,4,2);
        TRY(3,8,1);
        default: return -1;
    }
    #undef TRY
    return hipGetLastError();
}

extern "C" int r8_tail(const I2* x,const I2* w,const float* sx,const float* sw,
                       hip_bfloat16* out,const int64_t* p,const float* f,
                       int m,int k,int cfg,hipStream_t s) {
    if (m<1 || m>16 || (uintptr_t(x)&7) || (uintptr_t(w)&7)) return -1;
    #define T(K,N,R) choose<K,N,R>(x,w,sx,sw,out,p,f,m,cfg,s)
    switch(k) {
        case 5120: return T(5120,1792,false);
        case 1280: return p && f ? T(1280,32768,true) : T(1280,32768,false);
        case 4096: return T(4096,8192,false);
        case 8192: return T(8192,5120,false);
        default: return -2;
    }
}

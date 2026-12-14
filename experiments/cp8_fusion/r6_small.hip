#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>

using i2 = int __attribute__((ext_vector_type(2)));
using i4 = int __attribute__((ext_vector_type(4)));

// A 16x16 output tile per CTA. Waves partition K, so the only reduction
// before rounding is exact INT32 addition. No padding of real global inputs.
template<int Waves, int Groups>
__global__ void split_k(const i2* a, const i2* b, const float* sx, const float* sw,
                        hip_bfloat16* out, int m, int n, int k, int order) {
    int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    int col = blockIdx.x * 16 + lane % 16;
    int group = Groups == 1 ? 0 : col / 1024;
    int row = lane % 16;
    int stride = k / 8;
    const i2* x = a + ((row < m ? row : 0) * Groups + group) * stride;
    const i2* w = b + col * stride;
    i4 sum = {};
    // The first operand's row index maps to lane % 16 (output column).
    for (int base = wave * 4; base < stride; base += 4 * Waves) {
        int j = base + lane / 16;
        i2 va = x[j], vb = w[j];
        asm("v_mmac_i32_16x16x32_i8 %0, %1, %2, %0"
            : "+v"(sum) : "v"(vb), "v"(va));
    }
    if constexpr (Waves > 1) {
        __shared__ i4 partial[Waves-1][64];
        if (wave) partial[wave-1][lane] = sum;
        __syncthreads();
        if (wave) return;
        #pragma unroll
        for (int i = 0; i < Waves-1; ++i) sum += partial[i][lane];
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = lane / 16 + 4 * i;
        if (r < m) {
            float u = sx[r * Groups + group], v = sw[col];
            float z = order ? (float(sum[i]) * u) * v : float(sum[i]) * (u * v);
            out[r * n + col] = hip_bfloat16(z);
        }
    }
    return;
}

extern "C" int r6_small(const i2* a, const i2* b, const float* sx, const float* sw,
                         hip_bfloat16* out, int m, int n, int k, int waves,
                         int order, int groups, hipStream_t stream) {
    if (m < 1 || m > 16 || n % 16 || k % 32 ||
        (groups != 1 && !(groups == 8 && n == 8192))) return -1;
    #define LAUNCH(W,G) split_k<W,G><<<n/16,64*W,0,stream>>>(a,b,sx,sw,out,m,n,k,order)
    #define CASE(W) case W: if (groups==1) { LAUNCH(W,1); } else { LAUNCH(W,8); } break
    switch (waves) {
        CASE(1);
        CASE(2);
        CASE(4);
        CASE(8);
        default: return -2;
    }
    return hipGetLastError();
}

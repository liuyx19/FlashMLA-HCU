#include <hip/hip_runtime.h>
using I = int __attribute__((ext_vector_type(2)));
using F = float __attribute__((ext_vector_type(4)));
__global__ void probe(I* a, I* b, F* out) {
#if defined(__HIP_DEVICE_COMPILE__)
    int i=threadIdx.x;
    out[i]=__builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(a[i],b[i],F{},false,false);
#endif
    return;
}

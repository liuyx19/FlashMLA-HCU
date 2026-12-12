#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>

#define CHECK(call) do { auto status = (call); if (status != hipSuccess) { \
    fprintf(stderr, "%s\n", hipGetErrorString(status)); exit(1); } } while (0)

using i4 = int __attribute__((ext_vector_type(4)));
using i2 = int __attribute__((ext_vector_type(2)));
constexpr int chains = 8, iters = 4096, threads = 256;

__global__ void peak(i4* output) {
    i2 a = {0x01010101, 0x01010101}, b = a;
    i4 c[chains] = {};
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int j = 0; j < chains; ++j) {
            asm volatile("v_mmac_i32_16x16x32_i8 %0, %1, %2, %0"
                         : "+v"(c[j]) : "v"(a), "v"(b));
        }
    }
    i4 sum = {};
#pragma unroll
    for (int j = 0; j < chains; ++j) sum += c[j];
    output[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}

int main() {
    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));
    if (prop.warpSize != 64) return 2;
    int blocks = prop.multiProcessorCount * 32;
    i4* out;
    CHECK(hipMalloc(&out, sizeof(i4)*blocks*threads));
    hipEvent_t start, end;
    CHECK(hipEventCreate(&start));
    CHECK(hipEventCreate(&end));
    float times[31];
    for (int r = -10; r < 31; ++r) {
        CHECK(hipEventRecord(start));
        peak<<<blocks,threads>>>(out);
        CHECK(hipGetLastError());
        CHECK(hipEventRecord(end));
        CHECK(hipEventSynchronize(end));
        if (r >= 0) CHECK(hipEventElapsedTime(&times[r], start, end));
    }
    i4 check;
    CHECK(hipMemcpy(&check,out,sizeof(check),hipMemcpyDeviceToHost));
    if (check[0] != iters*chains*32) return 3;
    std::sort(times,times+31);
    double gops = double(blocks)*threads/64*chains*iters*(2*16*16*32)/1e9;
    printf("%s CU=%d GOP=%.6f median_ms=%.6f median_TOPS=%.6f fastest_TOPS=%.6f\n",
           prop.gcnArchName, prop.multiProcessorCount,gops,times[15],gops/times[15],gops/times[0]);
    CHECK(hipFree(out));
}

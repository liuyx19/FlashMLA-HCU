// SPDX-License-Identifier: Apache-2.0
// Enumerate installed W8A8 algorithms without touching the system tuning tables.
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdio>
#include <cstdint>
#include <memory>

namespace {
struct Plan {
    hipblasLtHandle_t handle{};
    hipblasLtMatmulDesc_t op{};
    hipblasLtMatrixLayout_t weight{}, x{}, y{};
    hipblasLtMatmulPreference_t pref{};
    hipblasLtMatmulHeuristicResult_t solutions[96]{};
    int count{};
    ~Plan() {
        if (pref) hipblasLtMatmulPreferenceDestroy(pref);
        if (y) hipblasLtMatrixLayoutDestroy(y);
        if (x) hipblasLtMatrixLayoutDestroy(x);
        if (weight) hipblasLtMatrixLayoutDestroy(weight);
        if (op) hipblasLtMatmulDescDestroy(op);
        if (handle) hipblasLtDestroy(handle);
    }
};
}
#define LT_CHECK(expr) do { auto rc=(expr); if(rc!=HIPBLAS_STATUS_SUCCESS) { \
    fprintf(stderr,"lt_plan.hip:%d status %d\n",__LINE__,int(rc)); return int(rc); } } while (0)
extern "C" int r8_lt_open(void** dst, int* count, int m,int n,int k,size_t max_bytes,
                          const void* sx, const void* sw, int mode) {
    *dst=nullptr;
    *count=0;
    auto p=std::make_unique<Plan>();
    LT_CHECK(hipblasLtCreate(&p->handle));
    LT_CHECK(hipblasLtMatmulDescCreate(&p->op,mode==1 ? HIPBLAS_COMPUTE_32F : HIPBLAS_COMPUTE_32I,
                                       mode==2 ? HIP_R_32I : HIP_R_32F));
    hipblasOperation_t trans=HIPBLAS_OP_T;
    LT_CHECK(hipblasLtMatmulDescSetAttribute(p->op,HIPBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
    auto scale=HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
    for (auto kind : {HIPBLASLT_MATMUL_DESC_A_SCALE_MODE,HIPBLASLT_MATMUL_DESC_B_SCALE_MODE})
        LT_CHECK(hipblasLtMatmulDescSetAttribute(p->op,kind,&scale,sizeof(scale)));
    LT_CHECK(hipblasLtMatmulDescSetAttribute(p->op,HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER,&sw,sizeof(sw)));
    LT_CHECK(hipblasLtMatmulDescSetAttribute(p->op,HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER,&sx,sizeof(sx)));
    LT_CHECK(hipblasLtMatrixLayoutCreate(&p->weight,HIP_R_8I,k,n,k));
    LT_CHECK(hipblasLtMatrixLayoutCreate(&p->x,HIP_R_8I,k,m,k));
    LT_CHECK(hipblasLtMatrixLayoutCreate(&p->y,HIP_R_16BF,n,m,n));
    LT_CHECK(hipblasLtMatmulPreferenceCreate(&p->pref));
    LT_CHECK(hipblasLtMatmulPreferenceSetAttribute(p->pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                  &max_bytes,sizeof(max_bytes)));
    LT_CHECK(hipblasLtMatmulAlgoGetHeuristic(p->handle,p->op,p->weight,p->x,p->y,p->y,p->pref,
                                           96,p->solutions,&p->count));
    *count=p->count;
    *dst=p.release();
    return 0;
}

extern "C" int r8_lt_run(Plan* p, const void* input, const void* weight, const void* sx,
                        const void* sw, void* output, void* scratch, size_t bytes, int index,
                        size_t* used, hipStream_t stream) {
    if (index<0 || index>=p->count) return -1;
    const auto& h=p->solutions[index];
    *used=h.workspaceSize;
    if (h.state!=HIPBLAS_STATUS_SUCCESS || h.workspaceSize>bytes) return -2;
    LT_CHECK(hipblasLtMatmulDescSetAttribute(p->op,HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER,&sw,sizeof(sw)));
    LT_CHECK(hipblasLtMatmulDescSetAttribute(p->op,HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER,&sx,sizeof(sx)));
    float a=1,b=0;
    return int(hipblasLtMatmul(p->handle,p->op,&a,weight,p->weight,input,p->x,&b,output,p->y,
                               output,p->y,&h.algo,scratch,bytes,stream));
}
extern "C" void r8_lt_close(Plan* p) { delete p; return; }

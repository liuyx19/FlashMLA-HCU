// SPDX-License-Identifier: Apache-2.0
#include "../../../s4b-attention-8rank/chain_source/native/dg_hist_score/score.hip"

namespace lightop::fp4_mqa {
extern "C" __attribute__((visibility("default")))
int r8_chunk(const detail::bf16_t *q, const uint8_t *k, const int *sf, const float *w,
             const int *lens, const int *ks, const int *ke, const float *sample, float *bounds,
             float *values, int *ids, int *counts, int *invalid, int m, int n,
             int first, int cap, int splits, int contiguous, int lo, int hi, hipStream_t stream) {
    if (m<=0 || n<=first || first%128 || first<512 || first>lo || lo%128 || lo>=hi ||
        hi>n || (hi!=n && hi%128) || cap<513 || cap>INT_MAX/m ||
        splits<1 || splits>(m+31)/32) return -1;
#ifndef R7_TAILS
    if (m%32 || hi%128) return -1;
#endif
    // Each subsequent chunk observes counts from the same stream. Only the
    // initial call validates lengths against the full (not truncated) width.
    if (lo==first) {
        prefix_bound<<<m,256,0,stream>>>(sample,ks,ke,bounds,values,ids,counts,
                                        invalid,first,cap,n,lens);
        auto rc=hipGetLastError();
        if (rc!=hipSuccess) return rc;
    }
    Compact params{bounds,ids,counts,invalid,cap,lo};
#ifdef R7_TAILS
    constexpr bool tail=true;
#else
    constexpr bool tail=false;
#endif
#ifdef R8_PREFIX_CTA
    // Only paired with spread + restore. The restore kernel must reject
    // all rows where ks != 0 or ke < span before any page is published.
    if (first!=4096 || n<61440 || n>262144) return -1;
    int span=((n-16384)/4096)*4096;
    if (lo<span) {
        int stop=std::min(hi,span);
        bf16_fp4_persistent128_q16_kernel<tail,false,true>
            <<<((stop-lo)/128)*splits,256,0,stream>>>(q,k,sf,w,ks,ke,values,m,stop,32,n,
                                                       splits,contiguous!=0,0,params);
        int rc=hipGetLastError();
        if (rc || hi==stop) return rc;
        params.prefix=lo=stop;
    }
#endif
    bf16_fp4_persistent128_q16_kernel<tail,tail>
        <<<((hi-lo+127)/128)*splits,256,0,stream>>>(q,k,sf,w,ks,ke,values,m,hi,32,n,
                                                     splits,contiguous!=0,0,params);
    return hipGetLastError();
}
}

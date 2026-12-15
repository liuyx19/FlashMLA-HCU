// SPDX-License-Identifier: Apache-2.0
// Independent dots retain the original channel and head order.
__device__ __forceinline__ void staged_dot(
    bf16_t q_lds[][Tile32x128::M * Tile32x128::PanelK],
    const uint32x4_t* b_reg, floatx4 (&dot)[2][2], floatx4 zero_c,
    const uint32x4_t (&first)[2],floatx4 (&sum)[2][2],
    const floatx4 (&prev)[2][2],float w0,float w1) {
    uint32x4_t a[4][2];
    a[0][0]=first[0];
    a[0][1]=first[1];
    #pragma unroll
    for (int f=1;f<R8_STAGE;f++)
        for (int m=0;m<2;m++) a[f][m]=ds_read_q_step(q_lds,m,f);
    #pragma unroll
    for (int frag=0;frag<4;frag++) {
        if (frag+R8_STAGE<4) {
            #pragma unroll
            for (int m=0;m<2;m++) a[frag+R8_STAGE][m]=ds_read_q_step(q_lds,m,frag+R8_STAGE);
        }
        asm volatile("s_setprio 1" ::: "memory");
        #pragma unroll
        for (int half=0;half<2;half++) {
            #pragma unroll
            for (int n=0;n<2;n++) {
                uint32x4_t b=b_reg[2*frag+n];
                uint32_t bv[2]={b[half*2],b[half*2+1]};
                #pragma unroll
                for (int m=0;m<2;m++) {
                    uint32_t av[2]={a[frag][m][half*2],a[frag][m][half*2+1]};
                    dot[m][n]=mmac_bf16_inline(av,bv,(frag||half)?dot[m][n]:zero_c);
                }
            }
        }
        asm volatile("s_setprio 0" ::: "memory");
#ifdef R8_FENCE
        __builtin_amdgcn_sched_barrier(0);
#endif
        int mu=frag/2,nu=frag&1;
        float w=mu?w1:w0;
        floatx4 active;
        #pragma unroll
        for (int j=0;j<4;j++) active[j]=detail::relu0_f32(prev[mu][nu][j]);
        detail::floatx2 weight={w,w};
        auto s=sum[mu][nu];
        s.xy=active.xy*weight+s.xy;
        s.zw=active.zw*weight+s.zw;
        sum[mu][nu]=s;
#ifdef R8_FENCE
        __builtin_amdgcn_sched_barrier(0);
#endif
    }
    return;
}

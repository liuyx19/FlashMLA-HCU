"""Generate isolated W-load variants without touching the replay source."""
import sys
from pathlib import Path

source=Path(sys.argv[1]).read_text()
variant=sys.argv[2]


def substitute(before,after):
    global source
    assert source.count(before)==1,before
    source=source.replace(before,after,1)


lds=variant.startswith("wl")
if lds:
    if variant=="wlfast_w":
        pre='''        alignas(1024) __shared__ float cache[1024];
        int m0=__builtin_amdgcn_readfirstlane(int(uintptr_t(cache))+wave*1024);
        asm volatile("s_mov_b32 m0, %1\\n\\t"
            "buffer_load_dwordx4 %0, %2, 0 offen offset:0 lds"
            :: "v"(threadIdx.x*16),"s"(m0),"s"(w_rsrc) : "memory");
'''
    else:
        pre='''        __shared__ float cache[1024];
        reinterpret_cast<floatx4*>(cache)[threadIdx.x]=
            reinterpret_cast<const floatx4*>(weights+tile_m*32)[threadIdx.x];
'''
    substitute("        QHeadIssuer q_issuer;",pre+"        QHeadIssuer q_issuer;")
    substitute("        issue_w_head_soffset(w_raw, w_rsrc, w_row_offset, 0);",
               '        w_raw=0.f; asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");')
    substitute("                issue_w_head_soffset(next_w_raw, w_rsrc, w_row_offset, head + 1);",
               "                next_w_raw=0.f;")
    substitute("""            w0 = __int_as_float(__builtin_amdgcn_ds_bpermute(
                w_addr0, __float_as_int(w_raw)));
            w1 = __int_as_float(__builtin_amdgcn_ds_bpermute(
                w_addr1, __float_as_int(w_raw)));""",
               """            w0=cache[head*32+(lane&15)];
            w1=cache[head*32+(lane&15)+16];""")
else:
    substitute("        float w_raw;\n#if R7_HEAD_PAIR",
               """        detail::floatx2 w_pair;
        const int offset=(lane&31)*8;
        float w_raw;
#if R7_HEAD_PAIR""")
    substitute("        issue_w_head_soffset(w_raw, w_rsrc, w_row_offset, 0);",
               '''        asm volatile("buffer_load_dwordx2 %0, %1, %2, 0 offen"
                   : "=&v"(w_pair) : "v"(offset),"s"(w_rsrc) : "memory");
        w_raw=w_pair[0];''')
    substitute("                issue_w_head_soffset(next_w_raw, w_rsrc, w_row_offset, head + 1);",
               '''                if ((head&1)==1) {
                    asm volatile("buffer_load_dwordx2 %0, %1, %2, %3 offen"
                       : "=&v"(w_pair) : "v"(offset),"s"(w_rsrc),"s"((head+1)*128) : "memory");
                    next_w_raw=w_pair[0];
                } else next_w_raw=w_pair[1];''')
Path("build",variant+".hip").write_text(source)

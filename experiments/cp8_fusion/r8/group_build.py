"""Specialize groups of four or eight successive heads, keeping one Q double buffer."""
from pathlib import Path
import sys

s=Path(sys.argv[1]).read_text()
variant=sys.argv[2]
size=int(variant[2])
direct=variant[3]=="d"
relaxed=variant[3]=="r"
assert size in (4,8)


def section(left,right,text):
    global s
    start=s.index(left,s.index("        QHeadIssuer q_issuer;"))
    end=s.index(right,start)
    s=s[:start]+text+s[end:]


section("#ifdef R8_W2","        asm volatile(\"s_barrier",'''        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
''')
section("        auto compute_head","            // Issue current-head",'''        auto compute_head = [&](auto prefetch_tag, int head, int stage, float wa, float wb, int sh) {
            constexpr bool prefetch = decltype(prefetch_tag)::value;
''' + ('''            float w0=wa, w1=wb;
''' if direct else '''            float w0=__int_as_float(__builtin_amdgcn_ds_bpermute(w_addr0+sh,__float_as_int(wa)));
            float w1=__int_as_float(__builtin_amdgcn_ds_bpermute(w_addr1+sh,__float_as_int(wa)));
'''))
section("#ifdef R8_W2","            floatx4 c_head",'''            if constexpr (prefetch) q_issuer.issue(stage ^ 1, head + 1);
''')
section('                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");',
        '#ifndef R8_NOW\n        accum_relu_paired(c_out, c_prev',
        ('' if relaxed else '                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");\n')+'''
                asm volatile("s_waitcnt vmcnt(0)\\n\\ts_barrier" ::: "memory");
            }
        };
        auto heads=[&](int h,auto last) {
''' + ('''            const floatx4* ptr=reinterpret_cast<const floatx4*>(weights+tile_m*32+h*32);
            floatx4 a=ptr[lane&15],b=ptr[16+(lane&15)];
''' if direct else f'''            auto packet=reinterpret_cast<const {"floatx4" if size==8 else "detail::floatx2"}*>(
                weights+tile_m*32+h*32)[lane];
''')+"".join(
        f'            compute_head({("std::bool_constant<!decltype(last)::value>{}" if i==size-1 else "std::true_type{}")},h+{i},{i%2},'
        + (f'a[{i}],b[{i}],0' if direct else f'packet[{i%(size//2)}],0,{128 if i>=size//2 else 0}')+');\n'
        for i in range(size))+f'''
        }};
#pragma unroll 1
        for (int h=0;h<32-{size};h+={size}) heads(h,std::false_type{{}});
        heads(32-{size},std::true_type{{}});
''')
Path("build",variant+".hip").write_text(s)

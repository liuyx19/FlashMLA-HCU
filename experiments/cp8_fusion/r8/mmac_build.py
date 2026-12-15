"""Generate isolated score schedules. Never replace the loaded replay library."""
import sys
from pathlib import Path

path,name=sys.argv[1:]
src=Path(path).read_text()
start=src.index("    floatx4 d;",src.index("floatx4 mmac_bf16_inline"))
end=src.index("#else",start)
if name=="reuse_w":
    new=src[start:end].replace('"=&v"(d)','"=v"(d)').replace('"v"(c)','"0"(c)')
else:
    new="""    using bf=short __attribute__((ext_vector_type(4)));
    return __builtin_amdgcn_mmac_f32_16x16x16bf16(__builtin_bit_cast(bf,a),__builtin_bit_cast(bf,b),c);
"""
src=src[:start]+new+src[end:]
if name=="bfree_w":
    src=src.replace("            __builtin_amdgcn_sched_barrier(0);","")
if name=="bfence_w":
    anchor="        const int previous = stage ^ 1;"
    assert src.count(anchor)==1
    src=src.replace(anchor,"        __builtin_amdgcn_sched_barrier(0);\n"+anchor)
Path("build",name+".hip").write_text(src)

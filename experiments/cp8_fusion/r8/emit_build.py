"""Generate variants of the final compact write in the isolated build tree."""
import sys
from pathlib import Path

src,name=sys.argv[1:]
text=Path(src).read_text()
text=text.replace('#ifdef R8_EMIT_8\n#include "emit.inc"\n#else\n','')
text=text.replace('#endif\n        }\n        // The next Q tile','        }\n        // The next Q tile')
pos=text.index("        // The output has local columns")
a=text.index("#pragma unroll",pos)
start=text.index("#pragma unroll",a+1)
stop=text.index("#else\n                if (abs_col >= start",start)
end=text.index("\n        }",stop)
assert text[start:end].count("const float bound = compact.limit[row];")==1
assert text[end:end+12].strip().startswith("}")
step=8 if "eight" in name or name.startswith("fast") else 4
mode="interior" in name or name.startswith("fast")
new="""            static_assert(NTiles==2);
            const float bound=compact.limit[row];
            const int left=tile_n+n_block+lane/16;
            constexpr int width=R8_EMIT;
            unsigned errors=0;
            const bool full=start<=tile_n && end>=tile_n+128 && num_k_tokens>=tile_n+128;
            #pragma unroll
            for (int offset=0;offset<8;offset+=width) {
                unsigned mask=0;
                #pragma unroll
                for (int i=0;i<width;i++) {
                    const int j=offset+i;
                    const float value=c_out[mu][j/4][j%4];
                    const int col=left+(j/4)*64+(j%4)*4;
                    bool valid=col>=start && col<end && col<num_k_tokens;
                    errors|=unsigned(valid && !isfinite(value));
                    mask|=unsigned(valid && value>=bound)<<i;
                }
                if (mask) {
                    int count=__builtin_popcount(mask);
                    int base=atomicAdd(compact.counts+row,count);
                    if (base+count>compact.capacity) errors|=2;
                    else {
                        #pragma unroll
                        for (int i=0;i<width;++i) {
                            if (mask&(1u<<i)) {
                                int at=row*compact.capacity+base++;
                                const int j=offset+i;
                                out[at]=c_out[mu][j/4][j%4];
                                compact.ids[at]=left+(j/4)*64+(j%4)*4;
                            }
                        }
                    }
                }
            }
            if (errors) atomicOr(compact.invalid,errors);""".replace("R8_EMIT",str(step))
if mode:
    a=new.index("                unsigned mask")
    b=new.index("                if (mask)")
    loop=new[a:b]
    cond="bool valid=col>=start && col<end && col<num_k_tokens;"
    change="                auto mark=[&](auto fast) {\n"+loop.replace(cond,cond.replace("=col", "=decltype(fast)::value || (col").replace("tokens;","tokens);"))+"                    return mask;\n                };\n"
    change+="                unsigned mask;\n                if (full) mask=mark(std::true_type{});\n                else mask=mark(std::false_type{});\n"
    new=new[:a]+change+new[b:]
Path("build",name+".hip").write_text(text[:start]+new+text[end:])

"""Read the gfx936 ELF notes and static instruction counts for the exact DSOs."""
import csv
import hashlib
import re
import subprocess
import sys
from pathlib import Path

llvm = Path("/public/software/compiler/dtk-26.04/llvm/bin")
out = Path("build/r7-isa")
out.mkdir(exist_ok=True)


def inspect(lib):
    name = lib.stem
    base = out / name
    digest = hashlib.sha256(lib.read_bytes()).hexdigest()
    # With no output operand objcopy rewrites the input ELF, even for a dump.
    subprocess.run([llvm/"llvm-objcopy", "--dump-section", f".hip_fatbin={base}.fatbin",
                    lib, f"{base}.copy"],check=True)
    assert hashlib.sha256(lib.read_bytes()).hexdigest()==digest,lib
    subprocess.run([llvm/"clang-offload-bundler","--type=o",f"--input={base}.fatbin",
                    f"--output={base}.hsaco","--targets=hipv4-amdgcn-amd-amdhsa--gfx936",
                    "--unbundle"],check=True)
    meta=subprocess.check_output([llvm/"llvm-readelf","--notes",f"{base}.hsaco"],text=True)
    base.with_suffix(".meta").write_text(meta)
    asm=subprocess.check_output([llvm.parent.parent/"aillvm/bin/llvm-objdump","-d","--mcpu=gfx936",
                                 f"{base}.hsaco"],text=True)
    base.with_suffix(".isa").write_text(asm)
    functions=dict(re.findall(r"(?ms)^[0-9A-Fa-f]+ <([^>]+)>:\n(.*?)(?=^[0-9A-Fa-f]+ <|\Z)",asm))
    for block in meta.split("  - .args:")[1:]:
        sym=re.search(r"\.name:\s+(_Z\S+)",block)
        if not sym:
            continue
        symbol=sym[1]
        body=functions[symbol]
        row=dict(lib=name,symbol=symbol,sha256=digest)
        for key in ["vgpr_count","sgpr_count","vgpr_spill_count","sgpr_spill_count",
                    "private_segment_fixed_size","group_segment_fixed_size"]:
            match=re.search(r"\."+key+r":\s+(\d+)",block)
            row[key]=int(match[1]) if match else None
        for op in ["v_mmac","s_waitcnt","s_barrier","ds_read","ds_write","buffer_load","global_load"]:
            row[op]=len(re.findall(r"(?m)^\s+"+op,body))
        yield row


if __name__=="__main__":
    rows=[]
    for arg in sys.argv[1:]:
        data=list(inspect(Path(arg)))
        assert data and any(r["s_waitcnt"] for r in data),arg
        if Path(arg).stem not in ("libr7_select","libr7_pages","libr7_publish","libr7_dense","libr7_quant",
                                 "libr8_finish","libr8_finish4","libr8_sort","libr8_stable",
                                 "libr8_bins4","libr8_bins8","libr8_bins16","libr8_bins4a",
                                 "libr8_bins8a","libr8_bins16a","libr8_append",
                                 "libr8_aos_select","libr8_resample",
                                 "libr8_subset","libr8_repair","libr8_checked_gather"):
            assert any(r["v_mmac"] for r in data),arg
        if Path(arg).stem in ("libr8_subset","libr8_repair"):
            assert all(any(s in r["symbol"] for r in data) for s in ("read_query","write_top")),arg
        if Path(arg).stem=="libr8_checked_gather":
            assert any(r["global_load"] or r["buffer_load"] for r in data),arg
        if Path(arg).stem.startswith(("libr8_bins","libr8_finish","libr8_append",
                                      "libr8_aos_select","libr8_resample")):
            assert all("select512" in r["symbol"] for r in data),arg
        print(arg,[(r["vgpr_count"],r["group_segment_fixed_size"],r["private_segment_fixed_size"],
                    r["v_mmac"],r["s_barrier"]) for r in data])
        rows.extend(data)
    with (out/"summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

"""Static counts from actual gfx936 code objects and Triton compiler metadata."""
import csv
import json
from pathlib import Path
import re
import subprocess
import sys


def analyze(path):
    src = path.with_suffix('.source').read_text()
    if not any(file in src for file in ('cp8_fusion.py','cp8_query.py','cp8_tune.py')):
        return
    info = json.loads(path.with_suffix('.json').read_text())
    m,k,n = re.search(r'tensor<(\d+)x(\d+)xi8> \* tensor<\d+x(\d+)xi8>',src).groups()
    asm = subprocess.check_output(['/public/software/compiler/dtk-26.04/aillvm/bin/llvm-objdump',
                                   '-d','--mcpu=gfx936',str(path)],text=True)
    meta = path.with_suffix('.amdgcn').read_text()
    def field(key):
        return int(re.search(r'\.'+key+r':\s+(\d+)',meta)[1])
    inst = [line.split('//')[0].strip() for line in asm.splitlines() if '//' in line]
    def count(exp):
        return sum(bool(re.match(exp,line)) for line in inst)
    return dict(kernel=path.stem, tile=f'{m}x{n}x{k}',waves=info['num_warps'],
                stages=info['num_stages'],vgpr=field('vgpr_count'),
                scratch=field('private_segment_fixed_size'),lds=info['shared'],
                mmac=count('v_mmac'),gld=count('(global|buffer|flat)_load'),
                ds_read=count('ds_read'),vm_wait=count('s_waitcnt .*vmcnt'),
                vm_drain=count(r's_waitcnt .*vmcnt\(0\)'),
                barrier=count('s_barrier'),cache_id=path.parent.name,
                has_rot=int('tt.load %' in src and 'tt.reshape' in src),
                code_object=str(path.name))


root = Path('../runtime-install/triton-cache')
rows = [analyze(p) for key in ('grouped_mm','expand','linear') for p in root.glob('*/'+key+'.hsaco')]
rows = [r for r in rows if r]
def emit(stream):
    writer = csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(sorted(rows,key=lambda r:(r['kernel'],r['tile'],r['cache_id'])))


if len(sys.argv) == 2:
    with open(sys.argv[1], 'w', newline='') as out:
        emit(out)
else:
    emit(sys.stdout)

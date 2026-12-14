"""Replay the published analysis without submitting GPU jobs or writing data."""
import csv
from collections import Counter
import json
from pathlib import Path

from results import read, validate, aggregate

JOBS={
    'final': ('r6final', (1425404,1425405,1425406,1425407,1425408,1425409,1425410,1425394)),
    'baseline': ('baseline', (1425432,1425501,1425519,1425520,1425521,1425522,1425523,1425401)),
    'warm': ('warm', (1425541,1425542,1425543,1425592,1425626,1425627,1425628,1425415)),
}


def verify(name,mode,jobs):
    folders=[Path("../replay-results")/f"fusion-{j}" for j in jobs]
    rows=read(folders,False)
    validate(rows,folders,mode)
    path=Path('docs/results')/f'cp8-r7-{name}.csv'
    with path.open() as f:
        exported=list(csv.DictReader(f))
    assert exported==[{k:str(v) if v is not None else '' for k,v in r.items()} for r in rows],path
    counters=Counter()
    maxima=Counter()
    for folder in folders:
        for f in folder.glob('*--rank*.json'):
            rank=json.loads(f.read_bytes())
            assert rank['chain_source']['sha256']=='4e4dae3f1572174ce3130f16f90e117ed35fc337923eda67951b52bf7df28547',f
            assert rank['pack_library_sha256']=='96cb40383e8fb545544b7858025d0ffc3475f4a07dd55cfa977d20541b6d86cd',f
            assert rank['order_sha256']=={
                'csa':'90fe2271b035dc6a01ecc495b4475ff417abf056b0bfea2d3a4d2223bd2bf418',
                'replay':'c3d54273e07b7b017b3aef646e7832e86127908431893ffa3099dc5a9042886b'},f
            for version in (rank['records'],rank['candidates']['r7']):
                for r in version:
                    assert not {'stages','tail'} & r.keys() and len(r['shape'])==2 and r['shape'][1]==5120,f
                    counters['measured' if not r['warm'] else 'warm']+=1
                    counters['state']+=int('persistent_state' in r)
                    if not r['warm']:
                        for k in ('capture_real','capture_pad'):
                            tag=r['variant']+'_'+k
                            maxima[tag]=max(maxima[tag],r[k])
    assert counters=={'measured':9216,'warm':7040,'state':2048},counters
    aggregate(name,rows)
    print(name,'CSV equivalent',dict(counters),'measured maxima',dict(maxima))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("Validation requires Python assertions")
    for name,(mode,jobs) in JOBS.items():
        verify(name,mode,jobs)

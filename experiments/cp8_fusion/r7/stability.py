"""Within-case paired resampling for one audited eight-shard run."""
import argparse
import csv
import json
from pathlib import Path
import random
from statistics import median


def sample_rows(path):
    with path.open() as f:
        summary=list(csv.DictReader(f))
    assert len(summary)==len({(r['length'],r['layer']) for r in summary})==64
    for row in summary:
        folder=Path('../replay-results')/row['job']
        prefix=f"length-{row['length']}-v6--layer{row['layer']}--rank"
        rank=[json.loads((folder/f"{prefix}{i}.json").read_bytes()) for i in range(8)]
        latencies=[]
        for key in ('records','r7'):
            data=[r[key] if key=='records' else r['candidates'][key] for r in rank]
            samples=[max(x['gpu_event_ms'] for x in it) for it in zip(*data) if not it[0]['warm']]
            assert len(samples)==9
            assert abs(median(samples)-float(row['base_ms' if key=='records' else 'optimized_ms']))<1e-8
            latencies.append(samples)
        yield latencies


def percent(a,b):
    return 100*(1-b/a)


def resample(cases,n,seed=936):
    # Each iteration is a pair. The set of 64 cases is fixed, not resampled.
    rng=random.Random(seed)
    deltas=[]
    for _ in range(n):
        before=after=0.
        for x,y in cases:
            idx=rng.choices(range(9),k=9)
            before+=median(x[i] for i in idx)
            after+=median(y[i] for i in idx)
        deltas.append(percent(before,after))
    return sorted(deltas)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('csv',type=Path,nargs='+')
    parser.add_argument('--draws',type=int,default=2000)
    args=parser.parse_args()
    for path in args.csv:
        cases=list(sample_rows(path))
        before,after=[sum(median(x) for x in group) for group in zip(*cases)]
        sims=resample(cases,args.draws)
        leave=[percent(before-median(x),after-median(y)) for x,y in cases]
        print(path.name,'sum-ms',round(before,3),round(after,3),'point-%',round(percent(before,after),3),
              'resample-%',*[round(sims[int(p*(len(sims)-1))],3) for p in (.025,.5,.975)],
              'leave-one-out-%',round(min(leave),3),round(max(leave),3))


if __name__=='__main__':
    main()

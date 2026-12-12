"""Aggregate per-rank stage and tail diagnostics from CP8 replay."""
from pathlib import Path
import csv
import json
import sys
from statistics import median


def cases(folder):
    for p in sorted(Path(folder).glob('*--rank0.json')):
        ranks = [json.loads(p.with_name(p.name.replace("rank0.", f"rank{i}.")).read_text())
                 for i in range(8)]
        assert all(r['rank']==i and r['case']==ranks[0]['case'] for i,r in enumerate(ranks))
        yield ranks[0]['case'], [tuple(x for x in r['records'] if not x['warm']) for r in ranks]


def stages(folder):
    for case,ranks in cases(folder):
        row = dict(case=case, n=len(ranks[0]))
        row['chain_ms'] = median(max(x['gpu_event_ms'] for x in it) for it in zip(*ranks))
        for stage in ('score','topk'):
            values = [[ [ms for tag,ms,_ in x['stages'] if tag==stage] for x in it]
                      for it in zip(*ranks)]
            counts = {len(v) for it in values for v in it}
            assert len(counts)==1
            row[stage+'_calls'] = counts.pop()
            row[stage+'_ms'] = median(max(map(sum,it)) for it in values)
        yield row


def tails(folder):
    for case,ranks in cases(folder):
        obs = [x['tail'] for row in ranks for x in row]
        for i in range(8):
            row = dict(case=case, row=i, records=len(obs),
                       min_kv=min(x['lengths'][i] for x in obs),
                       max_kv=max(x['lengths'][i] for x in obs))
            for name in ('query','ids','kv','attention','lse','output'):
                row[name+'_changed'] = sum(x[name][i]!=0 for x in obs)
            row['attention_max_abs'] = max(x['row_delta'][i] for x in obs)
            row['whole_call_repeat_mismatch'] = sum(any(x['same_input']) for x in obs)
            yield row


if __name__ == '__main__':
    for name,fn,folder in zip(('stages','tails'),(stages,tails),sys.argv[1:]):
        rows = list(fn(folder))
        with open('docs/results/cp8-r4-'+name+'.csv','w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)

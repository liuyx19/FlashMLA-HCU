"""Count row changes vs the first invocation in CP8_TAIL diagnostics."""
import argparse
from collections import Counter
import json
from pathlib import Path


def inspect(folder):
    paths=sorted(folder.glob('*--rank*.json'))
    assert len(paths)==8 and (folder/'summary.json').exists()
    stats=Counter()
    same_input=Counter()
    peak={}
    for path in paths:
        data=json.loads(path.read_bytes())
        for records in [data['records'],*data['candidates'].values()]:
            for record in records:
                label=record['variant']
                t=record['tail']
                for i,count in enumerate(t['same_input']):
                    same_input[label,i]+=int(count)
                n=record['real_rows']
                for kind,part in [('real',slice(None,n)),('pad',slice(n,None))]:
                    peak[label,kind]=max(peak.get((label,kind),0),record['capture_'+kind])
                    stats[label,kind,'rows']+=len(t['output'][part])
                    for k in ('query','ids','kv','attention','lse','output'):
                        stats[label,kind,k]+=sum(int(v!=0) for v in t[k][part])
    print('same-input element differences',dict(same_input))
    for label,kind in sorted(peak):
        print(label,kind,peak[label,kind],{k:v for (l,g,k),v in stats.items() if (l,g)==(label,kind)})


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    inspect(ap.parse_args().folder)

"""Summarize paired CP8 jobs. Partial data is only for screening."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from compare import compare


def aggregate(title,rows):
    if not rows:
        return
    def total(k):
        return sum(r[k] for r in rows)
    a,b=total("base_ms"),total("optimized_ms")
    wall=1-total("optimized_wall_ms")/total("base_wall_ms")
    print(f"{title:10} {len(rows):2} {a:8.3f} {b:8.3f} {100*(1-b/a):6.2f}% "
          f"wall {100*wall:6.2f}% wins {sum(r['saved_pct']>0 for r in rows):2} "
          f"iter {total('faster_iterations')}/{total('repeats')} "
          f"KV {total('base_state_fail')}/{total('optimized_state_fail')} "
          f"diff {total('unequal_measured')} fallbacks {total('fallback_bands')}")


def read(folders,partial):
    data=[]
    for folder in folders:
        files=list(folder.glob("*--rank0.json"))
        if not partial:
            assert files and (folder/"summary.json").is_file(),folder
        for f in files:
            if partial and len(list(folder.glob(f.name.replace("rank0.","rank*."))))!=8:
                continue
            data.append(compare(folder,f))
    data.sort(key=lambda r:(r["length"],r["layer"]))
    assert len({(r["length"],r["layer"]) for r in data})==len(data)
    assert len({(r["parent"],r["r7_options"],r["repeats"]) for r in data})<=1
    return data


def validate(data,folders,release=None):
    assert len(data)==64
    assert len(folders)==8 and all(len(list(f.glob("*--rank*.json")))==64 for f in folders)
    assert {r["layer"] for r in data}=={0,2,3,24}
    assert len({r["length"] for r in data})==16
    assert all(r["repeats"]==9 for r in data)
    hashes={}
    for f in folders:
        warmups=[]
        for p in f.glob("*--rank0.json"):
            d=json.loads(p.read_text())
            warmups.append(sum(r["warm"] for r in d["records"]))
            for k,v in d["r7_libraries"].items():
                assert hashes.setdefault(k,v)==v
        assert sorted(warmups)==[5]*7+[20],(f,warmups)
    print("libraries",hashes)
    if not release:
        return
    lengths={4096,4099,8192,8193,16384,16385,32768,32769,65536,65539,130000,
             131072,260000,262144,262147,524288}
    assert {r['length'] for r in data}==lengths
    parent='baseline' if release=='baseline' else 'r6final'
    assert {r['parent'] for r in data}=={parent}
    options={f'CP8_R7_{k}':'1' for k in ('STATE','ROWS','WIRE','META','REUSE','COMPACT',
              'REPAIR','LAZY','TAILS','PAGES','PUBLISH','SPLIT_LDS','ARENA','SPLIT_CSA')}
    options['CP8_R7_QUANT']='hip'
    if release=='warm':
        options['CP8_R7_KEEP_CACHE']='1'
    assert json.loads(data[0]['r7_options'])==options
    assert set(hashes)=={'split','split_csa','split_replay','rotcompact','tails',
                         'select','pages','publish','quant'},hashes
    for name,digest in hashes.items():
        lib=Path('build')/f'libr7_{name}.so'
        assert hashlib.sha256(lib.read_bytes()).hexdigest()==digest,lib
    with Path('docs/results/cp8-r6-final.csv').open() as f:
        expected_pack={(int(r['layer']),int(r['length'])):int(r['packed']) for r in csv.DictReader(f)}
    assert len(expected_pack)==64
    failures=Counter()
    for folder in folders:
        for path in folder.glob('*--rank*.json'):
            record=json.loads(path.read_bytes())
            case,layer=record['case'].split('/')
            packed=expected_pack[int(layer[5:]),int(case.split('-')[1])]
            for x in record['records']+record['candidates']['r7']:
                assert x['packed']==(0 if x['variant']=='baseline' else packed),(path,x['variant'])
                state=x.get('persistent_state')
                if not state or state['passed']:
                    continue
                failures[x['variant'],record['case']]+=1
                assert record['rank']==0 and record['case'] in {
                    f'length-{n}-v6/layer2' for n in (4099,8193,16385)},(path,state)
                assert state['failures'],path
                for issue in state['failures']:
                    assert issue['path']=="state['kv'][2][0]" and issue['reason']=='different-bytes',(path,issue)
                    assert issue['dtype']=='torch.uint8' and issue['shape'][1]==74880,(path,issue)
                    assert issue['spans'] and all(0<=s['first']<=s['last']<74880 for s in issue['spans']),(path,issue)
    print('state failures by version/case',dict(failures))
    for r in data:
        layer,length=r['layer'],r['length']
        h=Counter(json.loads(r['r7_paths']))
        assert r['hits']==1 and r['changed_rank_iterations']==72, (layer,length,h)
        packed=expected_pack[layer,length]
        assert h['split_lds']==72*packed*(layer==0) and h['split_csa']==72*packed*(layer in (2,3)),(layer,length,h)
        if layer==2:
            bands={524288:4,262144:2,260000:2}.get(length,0)
            assert h['compact']==h['publish_hip']==bands*72, (length,h)
            assert h['reuse_score']==72*(length in (32768,65536,131072)),(length,h)
    print('verified paired run',release)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("jobs",type=int,nargs="+")
    ap.add_argument("--csv",type=Path)
    ap.add_argument("--partial",action="store_true")
    ap.add_argument("--full",action="store_true")
    ap.add_argument("--release",choices=("r6final","baseline","warm"))
    ap.add_argument("--details",action="store_true")
    args=ap.parse_args()
    folders=[Path("../replay-results")/f"fusion-{j}" for j in args.jobs]
    rows=read(folders,args.partial)
    if not rows:
        sys.exit("No complete cases")
    if args.full or args.release:
        assert not args.partial
        validate(rows,folders,args.release)
    aggregate("all",rows)
    for layer in (0,2,3,24):
        aggregate(f"L{layer}",[r for r in rows if r["layer"]==layer])
    for lo,hi in [(1,16),(17,1025),(1026,4096)]:
        aggregate(f"{lo}-{hi}",[r for r in rows if lo<=r["rows"]<=hi])
    if args.details:
        for r in rows:
            print(r["length"],r["layer"],r["rows"],round(r["base_ms"],3),
                  round(r["optimized_ms"],3),round(r["saved_pct"],2),
                  " ".join(k for k in json.loads(r["r7_paths"]) if not k.startswith("reuse_")))
    paths=Counter()
    for r in rows:
        paths.update(json.loads(r["r7_paths"]))
    print("paths",dict(paths))
    print("largest output differences",*[max(r[k] for r in rows) for k in
             ("base_capture_max","optimized_capture_max","max_delta")])
    if "real_rows" in rows[0]:
        for kind in ("real","pad"):
            print(kind,"rows",sum(r[kind+"_rows"] for r in rows),
                  "max(base,trial,pair)",*[max(r[k+"_"+kind] for r in rows)
                                          for k in ("base","trial","pair")])
    if args.csv:
        assert not args.partial
        with args.csv.open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

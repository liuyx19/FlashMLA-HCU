"""Compare paired CP8 records using maximum-rank latency per iteration."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


def compare(folder, first):
    ranks = [json.loads((folder / first.name.replace('rank0.', f'rank{i}.')).read_text())
             for i in range(8)]
    case = ranks[0]['case']
    length, layer = case.split('/')
    candidate, = ranks[0]['candidates']
    times = []
    walls = []
    status = []
    error = []
    parent = ranks[0]['records'][0]['variant']
    for version in (parent, candidate):
        rows = [r['records'] if version == parent else r['candidates'][candidate] for r in ranks]
        assert all(r['case'] == case and r['rank'] == i for i, r in enumerate(ranks))
        assert len(set(map(len, rows))) == 1
        assert all(a['finite'] and a['variant'] == version for row in rows for a in row)
        measured = [it for it in zip(*rows) if not it[0]['warm']]
        times.append([max(x['gpu_event_ms'] for x in it) for it in measured])
        walls.append(median(max(x['wall_ms'] for x in it) for it in measured))
        status.append(sum(not x['persistent_state']['passed'] for row in rows
                          for x in row if 'persistent_state' in x))
        error.append(max(x['max_abs'] for row in rows for x in row))
    b, c = map(median, times)
    hits = {x['hits'] for row in rows for x in row}
    assert len(hits) == 1
    if candidate in ('r2','r2paired'):
        expect = int(rows[0][0]['shape'][0] >= 512)
        assert hits == {expect} and all(x['q_hits'] == expect for row in rows for x in row), case
    if candidate in ('r3safe','r3final'):
        assert hits == {1} and all(x['q_hits'] == int(x['shape'][0] >= 512)
                                  and x['linears'] == int(candidate=='r3final' and x['shape'][0] <= 16)
                                  for row in rows for x in row), case
    assert all(a['source_flashmla_calls'] == z['source_flashmla_calls']
               and a['shape'] == z['shape'] for r, row in zip(ranks, rows)
               for a, z in zip(r['records'], row))
    allrows = [x for r, row in zip(ranks, rows) for x in r['records'] + row]
    extra = {}
    if candidate in ('r7','r8'):
        from collections import Counter
        if candidate=='r8':
            assert parent in ('baseline','r7')
            assert all(rank['r8_options']==ranks[0]['r8_options'] for rank in ranks)
            for rank in ranks:
                for x,y in zip(rank['records'],rank['candidates']['r8']):
                    assert x['slot']==x['iteration']%2 and y['slot']==1-x['slot']
                    assert not x['r8_hits']
            extra['r8_options']=json.dumps(ranks[0]['r8_options'],sort_keys=True)
            extra['r8_paths']=json.dumps(Counter(tag for row in rows for x in row
                                      if not x['warm'] for tag in x['r8_hits']),sort_keys=True)
        else:
            assert parent in ('baseline','r6final','r7control')
        assert not list(folder.glob('*.prof')), folder
        props=('flashmla_library_sha256','indexer_score_sha256','order_sha256',
               'r7_options','r7_libraries','pack_library_sha256')
        assert all(all(rank[k]==ranks[0][k] for k in props) for rank in ranks)
        assert ranks[0]['flashmla_library_sha256']=='efa66de664164628b2b53b37d4aa084cf37b470f8a1b32599d414524783aa605'
        assert ranks[0]['indexer_score_sha256']=='96ba60b87aeb467d0ff7be73b9c525f4e5a93eb2a298fb4f5953c7e2dcd161e3'
        assert not {'CP8_R7_SCREEN','CP8_R7_CPU','CP8_R7_KV','CP8_R7_GEOMETRY',
                    'CP8_R7_STRESS','CP8_R7_STRESS_ALL','CP8_R7_STRESS_OFFSET'}.intersection(ranks[0]['r7_options'])
        assert all('stages' not in x for x in allrows)
        order=[x['warm'] for x in rows[0]]
        assert order==sorted(order,reverse=True) and order[0] and not order[-1], case
        for rank in ranks:
            for records in (rank['records'],rank['candidates'][candidate]):
                assert len(records)==len(order)
                for i,x in enumerate(records):
                    assert x['warm']==order[i] and x['iteration']==i
                    assert ('persistent_state' in x)==(i in (0,len(records)-1))
                    assert x['gpu_event_ms']>0 and x['wall_ms']>0
                    assert x['shape']==rows[0][0]['shape']
                    if x['variant']==parent and parent not in ('r7control','r7'):
                        assert not x['r7_hits']
                        if parent=='baseline':
                            assert not any(x[k] for k in (
                                'hits','q_hits','linears','overlap','pipe_tiles','score_hits',
                                'r6_hits','packed','csa_pack','topk_hits')), (case,x)
                        if parent=='r6final':
                            assert x['r6_tuned'] and x['hits']==1,case
            if parent=='r7control':
                for control,trial in zip(rank['records'],rank['candidates'][candidate]):
                    assert control['hits']==trial['hits']==1
                    assert control['r6_hits']==trial['r6_hits']
                    filtered=[h for h in trial['r7_hits'] if h!='reuse_band' and not h.startswith('band_')]
                    if control['iteration']==0:
                        # The first side creates the shared R7 workspaces in warmup 0.
                        assert control['warm'] and not any(h.startswith('reuse_') for h in control['r7_hits'])
                        assert {h for h in filtered if h.startswith('reuse_')}=={
                            'reuse_query','reuse_pack','reuse_packscale','reuse_maximum',
                            'reuse_lse','reuse_group','reuse_wo','reuse_woscale'}
                        filtered=[h for h in filtered if not h.startswith('reuse_')]
                    assert control['r7_hits']==filtered,(case,control['r7_hits'],filtered)
                    assert 'band_'+rank['r7_options']['CP8_R7_BAND'] in trial['r7_hits']
        paths=Counter(h for row in rows for x in row if not x['warm'] for h in x['r7_hits'])
        extra['r7_paths']=json.dumps(paths,sort_keys=True,separators=(',',':'))
        extra['r7_options']=json.dumps(ranks[0]['r7_options'],sort_keys=True,separators=(',',':'))
        extra['r7_libs']=json.dumps(ranks[0]['r7_libraries'],sort_keys=True,separators=(',',':'))
        extra['changed_rank_iterations']=sum(any(not h.startswith('dense_fallback') for h in x['r7_hits'])
                                            for row in rows for x in row if not x['warm'])
        extra['fallback_bands']=sum(n for h,n in paths.items() if h.startswith('dense_fallback'))
        extra['unequal_measured']=sum(not x['equal_to_first'] for x in allrows if not x['warm'])
        extra['state_checks_per_version']=16
        if ranks[0]['r7_options'].get('CP8_R7_ROWS')=='1':
            for rank in ranks:
                items=rank['records']+rank['candidates'][candidate]
                assert len({(x['real_rows'],x['row_source']) for x in items})==1
                for x in items:
                    assert max(x['capture_real'],x['capture_pad'])==x['max_abs']
                    assert max(x['pair_real'],x['pair_pad'])==x['delta_to_first']
            extra['real_rows']=sum(rank['records'][0]['real_rows'] for rank in ranks)
            extra['pad_rows']=8*rows[0][0]['shape'][0]-extra['real_rows']
            extra['row_sources']='+'.join(sorted({x['row_source'] for x in allrows}))
            for kind in ('real','pad'):
                extra['pair_'+kind]=max(x['pair_'+kind] for x in allrows)
                for prefix,v in [('base',parent),('trial',candidate)]:
                    extra[prefix+'_'+kind]=max(x['capture_'+kind] for x in allrows if x['variant']==v)
        extra['workspace_bytes']=max(x.get('r7_workspace_bytes',0) for x in allrows)
        for key,version in [('base',parent),('trial',candidate)]:
            sample=[x for x in allrows if x['variant']==version and not x['warm']]
            extra[key+'_peak_bytes']=max((x['torch_peak_bytes'] for x in sample
                                          if 'torch_peak_bytes' in x),default=None)
            extra[key+'_increment_bytes']=max((x['torch_peak_bytes']-x['torch_before_bytes']
                for x in sample if 'torch_peak_bytes' in x),default=None)
    if candidate in ('r6','r6final'):
        assert parent == 'r5'
        paths = {tuple(x['r6_hits']) for row in rows for x in row}
        t = rows[0][0]['shape'][0]
        expect = candidate=='r6' or t<=16 or 512<=t<=1025
        assert len(paths)==1 and all(paths)==expect, (case,paths)
        extra['r6_paths'] = '+'.join(paths.pop()) or 'r5'
        if candidate=='r6final' and expect:
            wanted = ('qa_hip4+qb_cached+grouped' if t<=16 else
                      'expand128+grouped_tuned'+('+requant' if t>=1024 else ''))
            assert extra['r6_paths']==wanted, (case,extra['r6_paths'])
        for field in ('packed','topk_hits','pipe_tiles','score_hits','csa_pack'):
            values = {x[field] for x in allrows}
            assert len(values)==1, (case,field)
            extra[field] = values.pop()
        assert all(r['order_sha256']==ranks[0]['order_sha256'] for r in ranks)
        assert all(a['iteration']==b['iteration'] and a['warm']==b['warm']
                   for r,row in zip(ranks,rows) for a,b in zip(r['records'],row))
    if candidate.startswith('r5'):
        for field in ('packed','topk_hits','pipe_tiles','score_hits','csa_pack'):
            values = {x.get(field,0) for row in rows for x in row}
            assert len(values)==1, (case,field)
            extra[field]=values.pop()
        assert all(r.get('order_sha256')==ranks[0].get('order_sha256') for r in ranks)
        extra['csa_sha']=ranks[0].get('order_sha256',{}).get('csa')
        if layer=='layer0' and extra['packed']:
            assert all(x['equal_to_first'] for x in allrows), case
        if extra['csa_pack']:
            assert all(row[0]['warm'] and row[0]['iteration']==0 for row in rows)
            assert layer in ('layer2','layer3') and extra['csa_pack']==1
            assert all(x['packed']==0 for r in ranks for x in r['records'])
    if candidate.startswith('r4'):
        for field in ('packed','topk_hits','pipe_tiles'):
            values = {x.get(field,0) for row in rows for x in row}
            assert len(values)==1, (case,field)
            extra[field]=values.pop()
        if extra['packed']:
            assert all(x['equal_to_first'] for x in allrows), case
        extra['pack_sha']=ranks[0].get('pack_library_sha256')
        assert all(r.get('pack_library_sha256')==extra['pack_sha'] for r in ranks)
    return dict(length=int(length.split('-')[1]), layer=int(layer[5:]), rows=rows[0][0]['shape'][0],
                candidate=candidate, hits=hits.pop(), base_ms=b, optimized_ms=c, saved_pct=100*(1-c/b),
                paired_delta_ms=median(x-y for x,y in zip(*times)),
                base_wall_ms=walls[0], optimized_wall_ms=walls[1],
                unequal_pairs=sum(not x['equal_to_first'] for x in allrows),
                max_delta=max(x['delta_to_first'] for x in allrows),
                base_state_fail=status[0], optimized_state_fail=status[1],
                base_capture_max=error[0], optimized_capture_max=error[1],
                repeats=len(measured), job=folder.name, sha256=ranks[0]['flashmla_library_sha256'],
                parent=parent, q_hits=rows[0][0].get('q_hits',0),
                linears=rows[0][0].get('linears',0),overlap=rows[0][0].get('overlap',0),
                faster_iterations=sum(x>y for x,y in zip(*times)),**extra)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folders', type=Path, nargs='+')
    parser.add_argument('--csv', type=Path)
    parser.add_argument('--replace-first-eight', type=Path, nargs='+')
    args = parser.parse_args()
    data = sorted([compare(folder, first) for folder in args.folders
                   for first in folder.glob('*--rank0.json')], key=lambda r:(r['length'],r['layer']))
    assert len(data) == len({(r['length'],r['layer']) for r in data})
    if args.replace_first_eight:
        extra = [compare(folder, first) for folder in args.replace_first_eight
                 for first in folder.glob('*--rank0.json')]
        def key(r):
            return r['length'], r['layer'], r['candidate'], r['sha256'], r['hits']
        replacement = {key(r):r for r in extra}
        assert len(data)==64 and len(extra)==len(replacement)==8
        assert set(replacement)=={key(r) for r in data if r['length'] in (4096,4099)}
        data = [replacement.get(key(r),r) for r in data]
    for group in ['all','active','fallback','small','bucket','previous',0,2,3,24]:
        sub = [r for r in data if group=='all' or group==r['layer'] or
               (group=='small' and r['rows'] in (512,513)) or
               (group=='bucket' and r['rows'] in (3962,3828)) or
               (group=='previous' and r['rows']>=1024 and r['rows'] not in (3828,3962)) or
               group==('active' if r['hits'] else 'fallback')]
        if not sub:
            continue
        b,c = [sum(r[k] for r in sub) for k in ('base_ms','optimized_ms')]
        print(group,len(sub),round(b,3),round(c,3),round(100*(1-c/b),2),
              'wins',sum(r['saved_pct']>0 for r in sub),
              'unequal',sum(r['unequal_pairs'] for r in sub),
              'state',sum(r['base_state_fail'] for r in sub),sum(r['optimized_state_fail'] for r in sub))
    if args.csv:
        args.csv.parent.mkdir(parents=True,exist_ok=True)
        with args.csv.open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=data[0].keys(),lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)


if __name__ == '__main__':
    main()

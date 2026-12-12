"""Summarize 64 cases by real row count, without attributing inherited paths."""
import csv
import sys
from statistics import median

rows = list(csv.DictReader(open(sys.argv[1])))
assert len(rows)==64 and len({(r['length'],r['layer']) for r in rows})==64
assert all(int(r['repeats'])==7 and r['parent']=='r2paired' for r in rows)
for label, filt in [
    ('all',lambda t:True), ('changed', lambda t:t<=16 or t>=2048),
    ('short',lambda t:t<=16), ('inherited',lambda t:512<=t<2048),
    ('WoA',lambda t:2048<=t<3072), ('both',lambda t:t>=3072),
]:
    part=[r for r in rows if filt(int(r['rows']))]
    b,c,bw,cw=[sum(float(r[key]) for r in part) for key in
               ('base_ms','optimized_ms','base_wall_ms','optimized_wall_ms')]
    print(label,len(part),round(b,3),round(c,3),round(100*(1-c/b),3),
          'wall',round(bw,3),round(cw,3),
          'wins',sum(float(r['saved_pct'])>0 for r in part),
          'paired',sum(int(r['faster_iterations']) for r in part),len(part)*7,
          'median_pct',round(median(float(r['saved_pct']) for r in part),3),
          'max_delta',max(float(r['max_delta']) for r in part))
print('state',[(r['length'],r['layer'],r['base_state_fail'],r['optimized_state_fail'])
               for r in rows if r['base_state_fail']!='0' or r['optimized_state_fail']!='0'])

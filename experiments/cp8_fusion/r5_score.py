"""Aggregate DG scheduling trials for the same captured tensors on eight ranks."""
import ast
import csv
import re
import sys
from pathlib import Path
from statistics import median
from collections import defaultdict

groups=defaultdict(dict)
for match in re.finditer(r'R5SCORE (\([^()\n]+\))',Path(sys.argv[1]).read_text()):
    rank,m,k,w,split,mode,same,valid,b,c=ast.literal_eval(match.group(1))
    groups[m,k,w,split,mode][rank]=same,valid,b,c
best={}
with open('docs/results/cp8-r5-score.csv','w',newline='') as f:
    out=csv.writer(f,lineterminator='\n')
    out.writerow('rows,keys,width,splits,mode,ranks,exact,valid,base_ms,test_ms'.split(','))
    for key,data in sorted(groups.items()):
        same,valid,b,c=zip(*data.values())
        out.writerow((*key,len(data),sum(same),sum(valid),median(b),median(c)))
        if len(data)==8 and all(same):
            trial=median(c),key[-2:],median(b)
            best[key[:3]]=min(trial,best.get(key[:3],trial))
print(len(groups),sum(map(len,groups.values())))
for shape,(c,plan,b) in best.items():
    print(shape,plan,round(b,3),round(c,3),round(100*(1-c/b),2))

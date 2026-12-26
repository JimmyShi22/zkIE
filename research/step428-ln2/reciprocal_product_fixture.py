"""Build separately committed Q19 adjacent-bound product columns; no provenance proof."""
import argparse
import math
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--residual", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
rows = np.fromfile(a.residual,dtype="<i8").reshape(64,768)
base=1<<20
shapes=[(2,2),(2,2),(4,8),(4,8)]
tables=[]
for na,nb in shapes:
    table=[]
    for col in range(na+nb):
        pairs=[(i,col-i) for i in range(na) if 0<=col-i<nb]
        if not pairs: pairs=[(0,0)]
        table.append(np.zeros((2*len(pairs)+3,256),dtype="<i8"))
    tables.append(table)
def digits(value,n):
    assert 0<=value<base**n
    return [(value>>(20*i))&(base-1) for i in range(n)]
def build(stage,aa,bb,row):
    carry=0;na=len(aa);nb=len(bb)
    for col in range(na+nb):
        pairs=[(i,col-i) for i in range(na) if 0<=col-i<nb]
        terms=[(aa[i],bb[j]) for i,j in pairs] or [(0,0)]
        total=carry+sum(x*y for x,y in terms)
        out,digit=divmod(total,base)
        assert out<1<<30
        vals=[x for x,_ in terms]+[y for _,y in terms]+[digit,carry,out]
        tables[stage][col][:,row]=vals
        carry=out
    assert carry==0
for r,raw in enumerate(rows[:60]):
    x=list(map(int,raw));mean,ra=divmod(sum(x),768)
    s=sum((v-mean)**2 for v in x)
    i=100000*(768*s-ra*ra)+768**2*(1<<102)
    j=100000*768**2*(1<<140)
    b=math.isqrt(j//i)
    assert b*b*i<=j<(b+1)*(b+1)*i
    build(0,digits(b,2),digits(b,2),r)
    build(1,digits(b+1,2),digits(b+1,2),r)
    build(2,digits(b*b,4),digits(i,8),r)
    build(3,digits((b+1)**2,4),digits(i,8),r)
a.out.mkdir(exist_ok=True,parents=True)
for stage,columns in enumerate(tables):
    for col,table in enumerate(columns):
        (a.out/f"stage-{stage}-column-{col:02}.i64le").write_bytes(table.tobytes())
print("32 product columns, 60 real rows, 196 padding lanes; separately bound fixtures")

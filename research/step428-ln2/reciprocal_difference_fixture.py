"""Build adjacent-bound borrow columns from real rows; components only."""
import argparse
import math
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
p.add_argument("--residual",type=Path,required=True)
p.add_argument("--out",type=Path,required=True)
a=p.parse_args()
rows=np.fromfile(a.residual,dtype="<i8").reshape(64,768)
base=1<<20
tables=[[np.zeros((5,256),dtype="<i8") for _ in range(12)] for _ in range(2)]
for row,raw in enumerate(rows[:60]):
    x=list(map(int,raw));m,ra=divmod(sum(x),768);s=sum((v-m)**2 for v in x)
    i=100000*(768*s-ra*ra)+768**2*(1<<102);j=100000*768**2*(1<<140)
    b=math.isqrt(j//i)
    for stage,(lhs,rhs) in enumerate(((j,b*b*i),((b+1)*(b+1)*i,j+1))):
        assert lhs>=rhs and lhs<base**12 and rhs<base**12
        borrow=0
        for col in range(12):
            l=(lhs>>(20*col))&(base-1);r=(rhs>>(20*col))&(base-1)
            value=l-r-borrow;out=int(value<0);digit=value+out*base
            assert 0<=digit<base
            tables[stage][col][:,row]=[l,r,digit,borrow,out]
            borrow=out
        assert borrow==0
a.out.mkdir(exist_ok=True,parents=True)
for stage,columns in enumerate(tables):
    for col,table in enumerate(columns):
        (a.out/f"stage-{stage}-column-{col:02}.i64le").write_bytes(table.tobytes())
print("24 borrow columns, 60 real rows, 196 padding lanes; separately bound fixtures")

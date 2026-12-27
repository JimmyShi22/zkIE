"""Build shared-limb Q19 B²*I row witnesses; no Model/source binding."""
import argparse,math
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
p.add_argument("--residual",type=Path,required=True)
p.add_argument("--out",type=Path,required=True)
a=p.parse_args()
rows=np.fromfile(a.residual,dtype="<i8").reshape(64,768)
base=1<<20
tables=np.zeros((35,256),dtype="<i8")
def digits(value,n):
    assert 0<=value<base**n
    return [(value>>(20*k))&(base-1) for k in range(n)]
for row,raw in enumerate(rows[:60]):
    x=list(map(int,raw));m,ra=divmod(sum(x),768);s=sum((v-m)**2 for v in x)
    i=100000*(768*s-ra*ra)+768**2*(1<<102);j=100000*768**2*(1<<140)
    b=math.isqrt(j//i);assert b*b*i<=j<(b+1)**2*i
    left=digits(b*b,4);right=digits(i,8);out=[];carries=[];carry=0
    for col in range(12):
        total=carry+sum(left[k]*right[col-k] for k in range(4) if 0<=col-k<8)
        carry,digit=divmod(total,base);out.append(digit)
        if col<11:carries.append(carry)
    assert carry==0 and len(carries)==11
    tables[:,row]=left+right+out+carries
a.out.write_bytes(tables.tobytes())
print("B²*I shared digits/carries: 60 real rows, 196 padding lanes")

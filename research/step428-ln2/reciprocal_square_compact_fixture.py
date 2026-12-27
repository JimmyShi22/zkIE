"""Shape-derived symmetric row-square fixtures, component tests only."""
import argparse
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--stats',type=Path,required=True);p.add_argument('--shift',type=int,required=True);p.add_argument('--columns',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();raw=a.stats.read_bytes();assert len(raw)==60*17*16
base=1<<20;r=(a.shift+19)//20;n=1+r+r*(r+1)//2;out=np.zeros((4*n+2*a.columns-1,64),dtype='<i8')
for row in range(60):
 vals0=[int.from_bytes(raw[(row*17+k)*16:(row*17+k+1)*16],'little',signed=True) for k in range(17)]
 vals=[vals0[1]]+[vals0[5+k] for k in range(r)]+[vals0[8+3*x+y] for x in range(r) for y in range(x,r)]
 for x in range(r):
  for y in range(r):assert vals0[8+3*x+y]==vals0[8+3*y+x]
 ds=[]
 for v in vals:
  assert -(1<<63)<=v<(1<<63);sign=-1 if v<0 else 1;mag=abs(v);assert mag<base**3;ds.append([sign*((mag>>(20*k))&(base-1)) for k in range(3)])
 def tri(x,y):
  if x>y:x,y=y,x
  return 1+r+x*r-x*(x-1)//2+(y-x)
 terms=[(0,2*a.shift)]+[(1+k,a.shift+1+20*k) for k in range(r)]+[(tri(x,y),20*(x+y)) for x in range(r) for y in range(r)]
 total=sum(vals[k]*(1<<shift) for k,shift in terms);assert 0<=total<base**a.columns
 output=[(total>>(20*k))&(base-1) for k in range(a.columns)];cols=[[] for _ in output]
 for k,shift in terms:
  for d in range(3):bit=shift+20*d;cols[bit//20].append(ds[k][d]*(1<<(bit%20)))
 carry=0;carries=[]
 for col in range(a.columns):
  carry,rem=divmod(carry+sum(cols[col])-output[col],base);assert rem==0 and -(1<<29)<=carry<(1<<29)
  if col+1<a.columns:carries.append(carry)
 assert carry==0;out[:,row]=vals+[v for d in ds for v in d]+output+carries
a.out.write_bytes(out.tobytes());print(f'60 real rows; {r} remainder limbs, {n} statistics, {a.columns} output limbs')

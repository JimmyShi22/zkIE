"""Symmetric signed statistics and exact row-square radix traces."""
import argparse
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--stats',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--shift',type=int,default=58);a=p.parse_args();raw=a.stats.read_bytes();assert len(raw)==60*17*16
out=np.zeros((63,64),dtype='<i8');base=1<<20;selected=[1,5,6,7,8,9,10,12,13,16];sym=[[4,5,6],[5,7,8],[6,8,9]]
for row in range(60):
 allv=[int.from_bytes(raw[(row*17+k)*16:(row*17+k+1)*16],'little',signed=True) for k in range(17)]
 assert allv[9]==allv[11] and allv[10]==allv[14] and allv[13]==allv[15]
 vals=[allv[k] for k in selected];ds=[]
 for v in vals:
  assert -(1<<63)<=v<(1<<63);sign=-1 if v<0 else 1;mag=abs(v);assert mag<base**3;ds.append([sign*((mag>>(20*k))&(base-1)) for k in range(3)])
 terms=[(0,2*a.shift)]+[(1+k,a.shift+1+20*k) for k in range(3)]+[(sym[x][y],20*(x+y)) for x in range(3) for y in range(3)]
 total=sum(vals[k]*(1<<shift) for k,shift in terms);assert 0<=total<base**12
 output=[(total>>(20*k))&(base-1) for k in range(12)];cols=[[] for _ in range(12)]
 for k,shift in terms:
  for d in range(3):bit=shift+20*d;cols[bit//20].append(ds[k][d]*(1<<(bit%20)))
 carry=0;carries=[]
 for col in range(12):
  carry,r=divmod(carry+sum(cols[col])-output[col],base);assert r==0 and -(1<<29)<=carry<(1<<29)
  if col<11:carries.append(carry)
 assert carry==0
 out[:,row]=vals+[v for d in ds for v in d]+output+carries
a.out.write_bytes(out.tobytes());print('60 real rows; symmetric statistics shared; zero component padding')

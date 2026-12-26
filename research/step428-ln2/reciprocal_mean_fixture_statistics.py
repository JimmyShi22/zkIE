"""Compute test statistics from an existing Q/R fixture; offline only."""
import argparse
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
t=np.fromfile(a.input,dtype='<i8').reshape(20,64,256)
result=[]
for row in range(60):
 z=list(map(int,t[:3,row,:].reshape(768)));r=[list(map(int,t[3+3*k:6+3*k,row,:].reshape(768))) for k in range(3)]
 stats=[sum(z),sum(v*v for v in z)]+[sum(v) for v in r]+[sum(x*y for x,y in zip(z,limb)) for limb in r]+[sum(x*y for x,y in zip(l,rr)) for l in r for rr in r]
 assert len(stats)==17
 result.extend(stats)
a.out.write_bytes(b''.join(v.to_bytes(16,'little',signed=True) for v in result));print('60 real-row Q/R statistics, offline fixture only')

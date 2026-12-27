"""Real-row mean relationship fixtures, broadcast here only for component test."""
import argparse, math
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--input-bits',type=int,required=True);p.add_argument('--reciprocal-bits',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
rows=np.fromfile(a.input,dtype='<i8').reshape(64,768);tables=np.zeros((20,64,256),dtype='<i8');base=1<<20;shift=a.input_bits+a.reciprocal_bits-12
for row,raw in enumerate(rows[:60]):
 x=list(map(int,raw));m,ra=divmod(sum(x),768);v=[q-m for q in x];s=sum(q*q for q in v);i=100000*(768*s-ra*ra)+768**2*(1<<(2*a.input_bits));j=100000*768**2*(1<<(2*(a.input_bits+a.reciprocal_bits)));b=math.isqrt(j//i);assert b>0 and b*b*i<=j<(b+1)**2*i
 qr=[divmod(q*b,1<<shift) for q in v];qsum=sum(q for q,r in qr);rs=[sum((r>>(20*k))&(base-1) for q,r in qr) for k in range(3)];br=b*ra;rhs=[(br>>(20*k))&(base-1) for k in range(3)];carry=0;carries=[]
 for k in range(3):
  total=carry+rs[k]+(qsum*(1<<(shift%20)) if k==shift//20 else 0)-rhs[k];carry,rem=divmod(total,base);assert rem==0
  if k<2:carries.append(carry)
 assert carry==0
 for idx,(q,r) in enumerate(qr):
  chunk,feature=divmod(idx,256);tables[chunk,row,feature]=q
  for k in range(3):tables[3+3*k+chunk,row,feature]=(r>>(20*k))&(base-1)
 for idx,value in enumerate([b%base,b//base,ra]+rhs+carries):tables[12+idx,row,:]=value
# Dummy padded rows use B=1, with zero inputs and RA=0.
tables[12,60:,:]=1
a.out.write_bytes(tables.tobytes());print('60 real rows, Q and R are explicit per-element input tables; component only')

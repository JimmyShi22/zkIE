"""Real-row numerator limbs for a standalone variance relation test."""
import argparse
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--residual',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--bits',type=int,default=51);a=p.parse_args()
rows=np.fromfile(a.residual,dtype='<i8').reshape(64,768);base=1<<20;tables=np.zeros((24,256),dtype='<i8')
def digits(x,n):
 assert 0<=x<base**n
 return [(x>>(20*k))&(base-1) for k in range(n)]
coeff=digits(76800000,2);eps=digits(768**2*(1<<(2*a.bits)),8)
for row,raw in enumerate(rows[:60]):
 x=list(map(int,raw));mean,ra=divmod(sum(x),768);s=sum((v-mean)**2 for v in x);sd=digits(s,7)
 variance=100000*(768*s-ra**2)+768**2*(1<<(2*a.bits));iv=digits(variance,8);carry=0;carries=[]
 for col in range(8):
  total=carry+sum(sd[k]*coeff[col-k] for k in range(7) if 0<=col-k<2)+eps[col]-(100000*ra**2 if col==0 else 0)-iv[col]
  carry,rem=divmod(total,base);assert rem==0 and -(1<<23)<=carry<(1<<23)
  if col<7:carries.append(carry)
 assert carry==0
 tables[:,row]=sd+[ra]+iv+carries+[ra+256]
tables[:,60:]=tables[:,0,None];a.out.write_bytes(tables.tobytes());print('variance numerator: 60 real rows, padded with first valid row; standalone sources')

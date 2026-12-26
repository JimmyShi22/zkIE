"""Adjacent-square shared-limb component fixture; sources remain external."""
import argparse, math
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--residual',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--fx',type=int,default=51);p.add_argument('--fb',type=int,default=19);a=p.parse_args()
rows=np.fromfile(a.residual,dtype='<i8').reshape(64,768);base=1<<20
tables=np.zeros((122,256),dtype='<i8')
def digits(x,n):
 assert 0<=x<base**n
 return [(x>>(20*k))&(base-1) for k in range(n)]
def mul(a,b):
 carry=0;out=[];c=[]
 for k in range(len(a)+len(b)):
  v=carry+sum(a[i]*b[k-i] for i in range(len(a)) if 0<=k-i<len(b))
  carry,d=divmod(v,base);out.append(d)
  if k<len(a)+len(b)-1:c.append(carry)
 assert carry==0
 return out,c
def subtract(a,b):
 borrow=0;out=[];c=[]
 for i in range(len(a)):
  v=a[i]-b[i]-borrow;borrow=int(v<0);out.append(v+borrow*base)
  if i<len(a)-1:c.append(borrow)
 assert borrow==0
 return out,c
for row,raw in enumerate(rows[:60]):
 x=list(map(int,raw));mean,ra=divmod(sum(x),768);s=sum((v-mean)**2 for v in x)
 i=100000*(768*s-ra*ra)+768**2*(1<<(2*a.fx));j=100000*768**2*(1<<(2*(a.fx+a.fb)))
 b=math.isqrt(j//i);assert b>0 and b*b*i<=j<(b+1)**2*i
 bd=digits(b,2);bp=digits(b+1,2);iv=digits(i,8);b2,c1=mul(bd,bd);bp2,c2=mul(bp,bp)
 low,c3=mul(b2,iv);high,c4=mul(bp2,iv);g1,q1=subtract(digits(j,12),low);g2,q2=subtract(high,digits(j+1,12))
 increment=(bd[0]+1)//base
 all_values=bd+bp+iv+b2+bp2+low+high+c1+c2+c3+c4+g1+g2+q1+q2+[increment]+digits(b-1,2)+[int((b-1)%base==base-1)]
 assert len(all_values)==122
 tables[:,row]=all_values
tables[:,60:]=tables[:,0,None];a.out.write_bytes(tables.tobytes());print('60 real rows; adjacent-square shared fixture, 122 tables; no source binding')

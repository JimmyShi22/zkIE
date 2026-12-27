"""Generate shape-derived row-plan witnesses from real GPT-2 inputs."""
import argparse, math
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--fx',type=int,required=True);p.add_argument('--fb',type=int,required=True);p.add_argument('--width',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
N=768;w=20;base=1<<w;rows=np.fromfile(a.input,dtype='<i8').reshape(64,N);shift=a.fx+a.fb-12;r=(shift+w-1)//w;span=(1<<a.width)-1;smax=N*span**2;imax=100000*N*smax+N**2*(1<<(2*a.fx));bmax=math.isqrt(100000<<(2*a.fb));b2max=bmax*bmax
limbs=lambda x:max(1,(x.bit_length()+w-1)//w)
bn=limbs(bmax);sn=limbs(smax);vn=limbs(imax);sqn=2*bn;pn=sqn+vn;on=limbs(b2max*smax);n=1+r+r*(r+1)//2
assert bn==2
length=1+2*bn+vn+2*sqn+2*pn+2*(sqn-1)+2*(pn-1)+2*pn+2*(pn-1)+(bn-1)+(bn-1)+sn+1+(vn-1)+1+n+3*n+on+(on-1)+(sqn+sn-1)
out=np.zeros((length,64),dtype='<i8')
def digits(x,n):
 assert 0<=x<base**n
 return [(x>>(w*k))&(base-1) for k in range(n)]
def mul(x,y):
 carry=0;v=[];cs=[]
 for col in range(len(x)+len(y)):
  total=carry+sum(x[i]*y[col-i] for i in range(len(x)) if 0<=col-i<len(y));carry,d=divmod(total,base);v.append(d)
  if col+1<len(x)+len(y):cs.append(carry)
 assert carry==0;return v,cs
def sub(x,y):
 borrow=0;v=[];cs=[]
 for i in range(len(x)):
  d=x[i]-y[i]-borrow;borrow=int(d<0);v.append(d+borrow*base)
  if i+1<len(x):cs.append(borrow)
 assert borrow==0;return v,cs
coef=digits(N*100000,2);const=digits(N*N*(1<<(2*a.fx)),vn)
for row,raw in enumerate(rows[:60]):
 x=list(map(int,raw));mean,ra=divmod(sum(x),N);center=[z-mean for z in x];S=sum(z*z for z in center);I=100000*(N*S-ra*ra)+N*N*(1<<(2*a.fx));J=100000*N*N*(1<<(2*(a.fx+a.fb)));B=math.isqrt(J//I);assert B>0 and B*B*I<=J<(B+1)**2*I
 bd=digits(B,bn);bp=digits(B+1,bn);bm=digits(B-1,bn);sd=digits(S,sn);iv=digits(I,vn);sq,sc=mul(bd,bd);sq2,sc2=mul(bp,bp);lo,lc=mul(sq,iv);hi,hc=mul(sq2,iv);lg,lb=sub(digits(J,pn),lo);ug,ub=sub(hi,digits(J+1,pn));inc=[int(bd[0]==base-1)];preinc=[int(bm[0]==base-1)]
 vc=[];carry=0
 for col in range(vn):
  total=carry+sum(sd[k]*coef[col-k] for k in range(sn) if 0<=col-k<len(coef))+const[col]-(100000*ra*ra if col==0 else 0)-iv[col];carry,rem=divmod(total,base);assert rem==0
  if col+1<vn:vc.append(carry)
 assert carry==0
 qr=[divmod(v*B,1<<shift) for v in center];z=[q for q,_ in qr];rl=[[(v>>(w*k))&(base-1) for _,v in qr] for k in range(r)]
 stats=[sum(v*v for v in z)]+[sum(x*y for x,y in zip(z,limb)) for limb in rl]+[sum(x*y for x,y in zip(rl[i],rl[j])) for i in range(r) for j in range(i,r)]
 ds=[]
 for val in stats:
  sign=-1 if val<0 else 1;ds.append([sign*z for z in digits(abs(val),3)])
 def tri(x,y):
  if x>y:x,y=y,x
  return 1+r+x*r-x*(x-1)//2+(y-x)
 terms=[(0,2*shift)]+[(1+k,shift+1+w*k) for k in range(r)]+[(tri(i,j),w*(i+j)) for i in range(r) for j in range(r)]
 output=digits(B*B*S,on);cols=[[] for _ in range(on)]
 for i,offset in terms:
  for d in range(3):bit=offset+w*d;assert bit//w<on;cols[bit//w].append(ds[i][d]*(1<<(bit%w)))
 rc=[];carry=0
 for col in range(on):
  carry,rem=divmod(carry+sum(cols[col])-output[col],base);assert rem==0
  if col+1<on:rc.append(carry)
 assert carry==0
 product_digits,product_carries=mul(sq,sd);assert product_digits[:on]==output and all(v==0 for v in product_digits[on:])
 values=[B]+bp+iv+sq+sq2+lo+hi+sc+sc2+lc+hc+lg+ug+lb+ub+inc+bm+preinc+sd+[ra]+vc+[ra+(1<<10)-N]+stats+[v for d in ds for v in d]+output+rc+product_carries
 assert len(values)==length,(len(values),length);out[:,row]=values
out[:,60:]=out[:,0:1];a.out.write_bytes(out.tobytes());print(f'60 rows; b={bn} S={sn} I={vn} product={pn} remainder={r} output={on} terminals={length}; repeated dummy rows')

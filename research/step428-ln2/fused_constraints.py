#!/usr/bin/env python3
"""Offline integer relation prototype only; this is not a proof or verifier."""
import math
N=768
RADIX=1 << 24
MEAN_RADIX=1 << 30
D_MIN=1 << 30
D_MAX=3 << 44
X_MAX=1 << 57
Z_MAX=1 << 17
TAU=1 << 23  # 0.5 in Q24; illustrative, not an accepted budget.
K=20
C=math.isqrt((N << (78+2*K))//100000)

def compute(row):
    if len(row)!=N or any(x < -X_MAX or x >= X_MAX for x in row): raise ValueError("input")
    a,ra=divmod(sum(row),N)
    v=[x-a for x in row]
    d=math.isqrt((sum(t*t for t in v)*100000+(N<<102))//(100000*N*(1<<24)))
    if not D_MIN<=d<D_MAX: raise ValueError("divisor")
    zr=[divmod(t,d) for t in v]
    z=[q for q,r in zr]; r=[r for q,r in zr]
    h,rh=divmod(C,d)
    if any(not -Z_MAX<=q<Z_MAX for q in z): raise ValueError("z")
    norm=sum(q*q for q in z)+(h*h//(1<<16))
    if abs(norm-(N<<24))>TAU: raise ValueError("normalization")
    return a,ra,d,z,r,h,rh

def verify(row,w):
    a,ra,d,z,r,h,rh=w
    if len(row)!=N or len(z)!=N or len(r)!=N: return False
    if any(x < -X_MAX or x >= X_MAX for x in row): return False
    if not -X_MAX<=a<X_MAX or not 0<=ra<N or not D_MIN<=d<D_MAX: return False
    # Two bounded integer limb equalities replace the overflowing raw sum.
    ah,al=divmod(a,MEAN_RADIX)
    parts=[divmod(x,MEAN_RADIX) for x in row]
    low=sum(l for _,l in parts)-N*al-ra
    if low%MEAN_RADIX: return False
    carry=low//MEAN_RADIX
    if abs(carry)>N or sum(hi for hi,_ in parts)!=N*ah-carry: return False
    # Mean via bounded sums of the already checked division terms.
    sum_z=sum(z); sum_r=sum(r)
    if not -N <= sum_z <= 0: return False
    if d*sum_z+sum_r != ra: return False
    if not 0<=rh<d or h*d+rh!=C: return False
    if not 0<=h<(1<<27): return False
    dhi,dlo=divmod(d,RADIX)
    for x,q,rem in zip(row,z,r):
        if not -Z_MAX<=q<Z_MAX or not 0<=rem<d: return False
        carry,lo=divmod(q*dlo,RADIX)
        hi=q*dhi+carry
        if not -(1<<36)<hi<(1<<36): return False
        if not 0<=lo<RADIX or hi*RADIX+lo!=x-a-rem: return False
    return abs(sum(q*q for q in z)+(h*h//(1<<16))-(N<<24))<=TAU

if __name__=="__main__":
    import argparse,json
    import numpy as np
    parser=argparse.ArgumentParser();parser.add_argument("--residual",required=True);args=parser.parse_args()
    x=np.fromfile(args.residual,dtype="<i8").reshape(64,768)
    for row in x[:60]:
        row=[int(y) for y in row];w=compute(row)
        assert verify(row,w)
    boundary_rows=[[0]*N,[-X_MAX]*N,[X_MAX-1]*N,[-X_MAX if i%2==0 else X_MAX-1 for i in range(N)]]
    for row in boundary_rows:
        assert verify(row,compute(row))
    row=[int(y) for y in x[0]];w=compute(row)
    for j in (0,1,2,3,4,5,6):
        v=list(w)
        if j in (3,4): v[j]=list(v[j]);v[j][0]+=1
        else: v[j]+=1
        assert not verify(row,v),j
    print(json.dumps({"valid_rows":60,"synthetic_boundary_rows":4,"mutation_categories":7,"status":"offline constraints only; not a cryptographic proof or formal validation"}))

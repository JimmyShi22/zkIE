#!/usr/bin/env python3
"""An exact lower bound for canonical LN1 floor-mean error."""
from fractions import Fraction as F
from math import isqrt
from bounds import N, EPS
x=[1]*(N-1)+[0]
a,ra=divmod(sum(x),N)
w=N*sum((v-a)**2 for v in x)-ra**2
i=100000*w+N*N*(1<<24)
j=N*N*100000*(1<<48)
b=isqrt(j//i)
z=[((v-a)*b)//4096 for v in x]
m=F(sum(x),N*4096)
v=sum((F(k,4096)-m)**2 for k in x)/N
u=F(1,4096)-m
assert u>0 and u*u<F(1,1000)**2*(v+EPS)
assert F(z[0],4096)>F(71,1000)
assert b==1295263 and a==0
print(f"A={a} B={b} normalized_L={z[0]}/4096")
print("canonical normalized value exceeds ideal by more than 0.07")

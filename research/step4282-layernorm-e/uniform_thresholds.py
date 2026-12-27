#!/usr/bin/env python3
"""Exact counterexample for uniform absolute statistical tolerances.

Numerical relations only: does not evaluate any proof implementation.
"""
from fractions import Fraction as F
from math import isqrt
from bounds import N, EPS

FX=51

def calc(x, forced_b=None):
    a, rem = divmod(sum(x),N)
    w = N*sum((v-a)**2 for v in x)-rem**2
    i = 100000*w + N*N*(1 << (2*FX))
    j = N*N*100000*(1 << (2*FX+24))
    canonical=isqrt(j//i)
    b=canonical if forced_b is None else forced_b
    divmod_values=[divmod((v-a)*b,1<<FX) for v in x]
    z=[q for q, r in divmod_values]
    assert all((v-a)*b==(1<<FX)*q+r and 0<=r<(1<<FX)
               for v,(q,r) in zip(x,divmod_values))
    mean=abs(F(sum(z),N*4096))
    moment=abs(F(sum(v*v for v in z),N*(1<<24))+EPS*F(b*b,1<<24)-1)
    assert 1<=b<=1295268 and all(-(1<<17)<=v<(1<<17) for v in z)
    return a,canonical,b,z,mean,moment

# Canonical, admitted extreme row. Any globally complete absolute thresholds
# must be at least its mean and moment deviations.
limit=(1<<57)-1
canonical=calc([-limit]*(N//2)+[limit]*(N//2))
assert canonical[1] == 63
# A different admitted row and noncanonical B, satisfying both of those
# necessary thresholds, plus the exact floor product and integer ranges.
x=[0]*(N-1)+[63*(1<<FX)]
a,b0,b,z,mean,moment=calc(x,1776)
assert mean<=canonical[4] and moment<=canonical[5]
m=F(sum(x),N*(1<<FX))
v=sum((F(k,1<<FX)-m)**2 for k in x)/N
u=F(63)-m
assert u>0 and u*u>F(275,10)**2*(v+EPS)
assert F(z[-1],4096)<F(273,10)
print(f"canonical_thresholds_mean={float(canonical[4]):.12f} moment={float(canonical[5]):.12f}")
print(f"alternative_mean={float(mean):.12f} moment={float(moment):.12f}")
print(f"A={a}, canonical_B={b0}, alternative_B={b}, last_L={z[-1]}/4096")
print("Alternative satisfies all stated numerical constraints and differs from ideal last normalized value by more than 0.2.")

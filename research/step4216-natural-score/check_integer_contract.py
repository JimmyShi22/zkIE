"""Exact host-integer reference for the proposed natural-Score composition.
No field prover/verifier is implemented or exercised by this script.
"""
import itertools
import json

P = 2**64 - 2**32 + 1
B = 2**62
E = 2**55

def reference(x, c, f):
    a, h, K = 2**(51-f), 2**(50-f), 12*2**f
    j, low = divmod(c+B, B)
    q, r = divmod(x-c+h, a)
    index, tail = max(q+K, 0), max(-q-K, 0)
    k, t = divmod(tail, B//a)
    return j, low, index, tail, k, t, r

results=[]
for f in (10,12,14):
    a, h, K = 2**(51-f), 2**(50-f), 12*2**f
    L=B//a
    # Bound the affine residual using only independently constrained ranges.
    # e=x+(1+k-j)B-c+h-aI+aK+at-r.
    # k<=j<=2 gives -1<=1+k-j<=1.
    emin=-B-B-(B-1)+h-a*K+a*K-(a-1)
    emax=B+B+h+a*K+a*(L-1)
    assert -P<emin<=emax<P
    assert K*(3*L-1)<P
    checked=0
    cs=(-B,-B+1,-1,0,1,B-1,B,B+1,B+E-1,B+E)
    for c in cs:
        candidates={-B,B,0,c,c-1,c-a*K,c-a*K-1,
                    c-a*K-h,c-a*K-h-1,c-h,c-h-1}
        for x in sorted(candidates):
            if not -B<=x<=B or x>c:
                continue
            j,low,i,tail,k,t,r=reference(x,c,f)
            assert j in (0,1,2) and 0<=low<B
            assert j!=2 or low<=E
            assert 0<=i<=K and 0<=k<=j and 0<=t<L and 0<=r<a
            assert i*tail==0 and tail==k*L+t
            assert x-c+k*B+h==a*(i-K-t)+r
            assert i!=K or r<=h
            assert i==max((x-c+h)//a+K,0)
            checked+=1
    results.append(dict(exp_fraction_bits=f, score_bound=B, c_upper=B+E,
        delta_lower=-2*B-E, delta_fits_i64=False, tail_low_bits=62-(51-f),
        remainder_bits=51-f, affine_residual_min=emin,
        affine_residual_max=emax, field_modulus=P, checked_boundary_pairs=checked))
# Small integer exhaustive analogue checks completeness and reconstruction.
small_checks=0
for bbits in (4,5):
    b=1<<bbits
    for shift in (1,2):
        a=1<<shift; h=a//2; cutoff=2; ell=b//a
        for c in range(-b,b+3):
            j,low=divmod(c+b,b)
            for x in range(-b,b+1):
                if x>c: continue
                q,r=divmod(x-c+h,a)
                i,tmax=max(q+cutoff,0),max(-q-cutoff,0)
                k,t=divmod(tmax,ell)
                assert k<=j and i<=cutoff
                assert i!=cutoff or r<=h
                assert x-c+k*b+h==a*(i-cutoff-t)+r
                small_checks+=1
small_accepted=0
for bbits in (4,5):
    b=1<<bbits
    for shift in (1,2):
        a=1<<shift; h=a//2; cutoff=2; ell=b//a
        for c in range(-b,b+3):
            j,low=divmod(c+b,b)
            for i,k,t,r in itertools.product(range(cutoff+1),range(j+1),range(ell),range(a)):
                tail=k*ell+t
                if i*tail or (i==cutoff and r>h): continue
                x=c-k*b-h+a*(i-cutoff-t)+r
                if not -b<=x<=b: continue
                assert x<=c
                q,rr=divmod(x-c+h,a)
                assert (i,tail,r)==(max(q+cutoff,0),max(-q-cutoff,0),rr)
                small_accepted+=1
print(json.dumps(dict(status='integer-reference-only',
    exhaustive_small_accepted_witnesses=small_accepted,
    exhaustive_small_completeness_cases=small_checks, configurations=results),indent=2))

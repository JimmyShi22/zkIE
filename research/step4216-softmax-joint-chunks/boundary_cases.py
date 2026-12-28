"""Integer-only checks for the research layouts; not a proof-system test."""
B=1<<62
E=1<<55
A=1<<37
H=A//2
K=12<<14
L=B//A

def chunks(x,widths):
    out=[]
    for bits in widths:
        out.append(x&((1<<bits)-1))
        x >>= bits
    assert x==0
    return out

def combine(values,widths):
    total=0
    shift=0
    for value,bits in zip(values,widths):
        assert 0<=value<1<<bits
        total+=value<<shift
        shift+=bits
    return total

cvals=[-B,-B+1,-1,0,1,B-1,B,B+1,B+E]
xvals=[-B,-B+1,-1,0,1,B-1,B]
deltas=[0,-1,-H-1,-H,-H+1,-A,-A*K-H-1,-A*K-H,-A*K-H+1,-A*(K+1)]
cases=0
for c in cvals:
    j=(c+B)//B
    assert 0<=j<=2
    for x in sorted(set(xvals+[c+d for d in deltas])):
        if not (-B<=x<=B and x<=c): continue
        d=x-c
        q=(d+H)//A
        r=(d+H)%A
        idx=max(q+K,0)
        tail=max(-q-K,0)
        high,low=divmod(tail,L)
        assert 0<=idx<=K and idx*tail==0 and 0<=r<A and high<=j
        assert d+H==A*(idx-K-tail)+r
        assert x-c+high*B+H==A*(idx-K-low)+r
        assert idx!=K or r<=H
        for rw,tw in [([16,16,5],[16,9]),([13,12,12],[13,12])]:
            assert combine(chunks(r,rw),rw)==r
            assert combine(chunks(low,tw),tw)==low
        cases+=1
# Full residual arithmetic, not any single observed sample, controls no-wrap.
P=(1<<64)-(1<<32)+1
assert 3*B+H+A*K-A<P
assert K*(3*L-1)<P
print(f"boundary_cases={cases} layouts=2 integer_reconstruction=ok capacity_checks=ok")

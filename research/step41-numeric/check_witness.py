#!/usr/bin/env python3
"""Independent functional checks of recorded integer-division and row witnesses."""
import argparse
import math
import subprocess
from reference import Generator, nearest

def check(binary, seed, custom):
    cmd=[binary,str(seed)]
    if custom is not None: cmd.extend(str(x) for row in custom for x in row)
    lines=subprocess.check_output(cmd,text=True).splitlines()
    counts={"round":0,"sqrt":0,"row":0}
    table=[65536]
    for _ in range(128): table.append(nearest(table[-1]*61566,65536))
    for line in lines:
        kind,*parts=line.split()
        counts[kind]+=1
        if kind=="round":
            _,n,d,q,r,y=parts
            n,d,q,r,y=map(int,(n,d,q,r,y))
            trunc=(abs(n)//d)*(-1 if n<0 else 1)
            assert d>0 and q==trunc and r==n-q*d and abs(r)<d
            assert y==nearest(n,d)
        elif kind=="sqrt":
            _,rad,root=parts
            rad,root=int(rad),int(root)
            assert root==math.isqrt(rad)
        elif kind=="row":
            head,token,maximum,size=map(int,parts[:4])
            values=list(map(int,parts[4:]))
            scores=values[:size];terms=values[size:2*size];probs=values[2*size:]
            assert head in (0,1) and token in (0,1,2) and size==token+1
            assert len(values)==3*size and maximum==max(scores)
            expected=[0 if maximum-x>2048 else table[nearest(maximum-x,16)] for x in scores]
            assert terms==expected
            assert probs==[nearest(x*256,sum(terms)) for x in terms]
        else:
            raise AssertionError(kind)
    assert counts["round"]>0 and counts["sqrt"]==7 and counts["row"]==6
    return counts

def main():
    p=argparse.ArgumentParser()
    p.add_argument("binary")
    p.add_argument("--seeds",type=int,default=100)
    args=p.parse_args()
    totals={"round":0,"sqrt":0,"row":0}
    for seed in range(args.seeds):
        for custom in (None,Generator(seed^0x9e3779b97f4a7c15).matrix(3,4)):
            for key,n in check(args.binary,seed,custom).items(): totals[key]+=n
    print(f"{args.seeds*2} forwards: {totals['round']} rounds, {totals['sqrt']} square roots, {totals['row']} attention rows verified")

if __name__=="__main__":
    main()

#!/usr/bin/env python3
import subprocess,sys
table=[0,0,-1,-3,-6,-14,-41,-39,0,89,215,370,506,637,767,896,1024]
def expected(x):
 if x<=-1024:return 0
 if x>=1024:return x
 i,r=divmod(x+1024,128)
 n=table[i]*(128-r)+table[i+1]*r
 q,r=divmod(n,128)
 return q+(r>64 or (r==64 and q%2==1))
rows=subprocess.check_output([sys.argv[1]],text=True).splitlines()
xs=list(range(-4096,4097))+[-(1<<30),1<<30]
for line,x in zip(rows,xs):
 actual_x,actual=map(int,line.split())
 assert actual_x==x and actual==expected(x),(x,actual,expected(x))
assert len(xs)==8195
print(f"{len(xs)} boundary and integer-grid cases match")

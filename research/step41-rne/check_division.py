#!/usr/bin/env python3
"""Independent exact integer oracle for a bounded signed division grid."""
import subprocess
import sys

def rne(n,d):
    sign=-1 if n<0 else 1
    q,r=divmod(abs(n),d)
    return sign*(q + (2*r>d or (2*r==d and q%2==1)))

count=0
for line in subprocess.check_output([sys.argv[1]],text=True).splitlines():
    n,d,q=map(int,line.split())
    assert q==rne(n,d),(n,d,q,rne(n,d))
    count+=1
assert count==32*1025,count
print(f"{count} signed numerator/denominator cases match")

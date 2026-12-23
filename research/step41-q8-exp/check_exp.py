#!/usr/bin/env python3
"""Independent Q8 fixed-table and original-input cutoff oracle."""
import subprocess
import sys

def nearest(n,d):
    q,r=divmod(n,d)
    return q+(2*r>d or (2*r==d and q%2==1))
table=[65536]
for _ in range(128): table.append(nearest(table[-1]*61566,65536))
count=0
for line in subprocess.check_output([sys.argv[1]],text=True).splitlines():
    z,value=map(int,line.split())
    expected=0 if z < -2048 else table[nearest(-z,16)]
    assert value==expected,(z,value,expected)
    count+=1
assert count==4099,count
print(f"{count} cutoff/grid/domain cases match")

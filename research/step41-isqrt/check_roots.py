#!/usr/bin/env python3
"""Independent integer square-root oracle for square-neighbor cases."""
import math
import subprocess
import sys

count=0
for line in subprocess.check_output([sys.argv[1]],text=True).splitlines():
    value,root=map(int,line.split())
    assert root==math.isqrt(value),(value,root)
    count+=1
assert count==11568,count
print(f"{count} square-neighbor/boundary cases match")

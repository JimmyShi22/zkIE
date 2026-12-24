#!/usr/bin/env python3
"""Export native data as an integer-reference fixture, not an execution witness."""
import argparse,json
from pathlib import Path
from fractions import Fraction
import numpy as np
from numeric_reference import reference,digest
p=argparse.ArgumentParser();p.add_argument("native",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
d=np.load(a.native); x=d["input"]; g=d["gamma"]; b=d["beta"]
cases=[]
for bits in (8,10,12):
 rows=[]
 for r in x:
  q=reference(r,g,b,Fraction(1,100000),bits,bits,bits,bits)
  rows.append({k:q[k] for k in ("X","G","beta","A","RA","Q","R","D","L","B","U","T","Z","Y","E")})
 cases.append({"bits":bits,"rows":rows})
a.output.write_text(json.dumps({"native_sha256":digest(a.native),"cases":cases},separators=(",",":"))+"\n")

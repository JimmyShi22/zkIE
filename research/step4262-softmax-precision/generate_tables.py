#!/usr/bin/env python3
"""Direct Q14 EXP tables, with Decimal outward-enclosure checks."""
import argparse, decimal, hashlib, json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('--out',type=Path,required=True)
a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=True)
bits=[10,11,12,13,14,15,16,17,18,20]
indices=np.arange(-(16<<14),1,dtype=np.int64)
exps=np.exp(indices.astype(np.float64)/2**14)
tables={f:np.rint(exps*(2**f)).astype('<i8') for f in bits}
ec=decimal.Context(prec=80,rounding=decimal.ROUND_HALF_EVEN)
mc=decimal.Context(prec=120,rounding=decimal.ROUND_HALF_EVEN)
den=decimal.Decimal(1<<14)
for i,k in enumerate(indices):
    center=ec.exp(decimal.Decimal(int(k))/den)
    lo,hi=ec.next_minus(center),ec.next_plus(center)
    for f in bits:
        a1=mc.multiply(lo,decimal.Decimal(1<<f)).to_integral_value(rounding=decimal.ROUND_HALF_EVEN)
        b1=mc.multiply(hi,decimal.Decimal(1<<f)).to_integral_value(rounding=decimal.ROUND_HALF_EVEN)
        if a1 != b1 or int(a1) != int(tables[f][i]):
            raise ValueError(f'ambiguous or mismatched f={f}, index={k}: [{a1},{b1}], got {tables[f][i]}')
    if i % 65536==0: print('certified',i,flush=True)
out={}
for f,table in tables.items():
    path=a.out/f'exp-q14-q{f}.i64le'
    path.write_bytes(table.tobytes())
    out[str(f)]={'count':len(table),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                 'first':int(table[0]),'last':int(table[-1]),'nonzero':int(np.count_nonzero(table))}
(a.out/'tables.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))

"""Compact fixture for a row graph."""
import argparse
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--shift',type=int,required=True);p.add_argument('--reciprocal-bits',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
t=np.fromfile(a.input,dtype='<i8').reshape(20,64,256);r=(a.shift+19)//20;columns=max((a.reciprocal_bits+10+19)//20,r,a.shift//20+1)
assert 1<=r<=3 and 1<=columns<=3
arrays=[*t[:3]]
for k in range(r):arrays.extend(t[3+3*k:6+3*k])
arrays.append(t[12]+(t[13]<<20));arrays.append(t[14]);arrays.extend(t[15:15+columns]);arrays.extend(t[18:18+columns-1])
out=np.stack(arrays);a.out.write_bytes(out.tobytes());print(f'60 rows, r={r}, rhs={columns}, tensors={len(out)}; repeated component padding')

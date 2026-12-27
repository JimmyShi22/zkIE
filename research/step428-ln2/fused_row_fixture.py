#!/usr/bin/env python3
"""Save reproducible per-row fused prototype inputs from authenticated data."""
import argparse,hashlib,math
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--residual',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
if hashlib.sha256(a.residual.read_bytes()).hexdigest()!='f61def46690eb258c3da7c0ec64590d5309f977ee5f6201107746bc38672f0a6': raise ValueError('unexpected fixture')
x=np.fromfile(a.residual,dtype='<i8').reshape(64,768);c=math.isqrt((768<<118)//100000);rows=[]
for r in x:
 row=[int(t) for t in r];mean=sum(row)//768;v=[t-mean for t in row]
 d=math.isqrt((sum(t*t for t in v)*100000+(768<<102))//(100000*768*(1<<24)));rows.append([mean,d,c//d])
a.out.mkdir(parents=True,exist_ok=True)
np.asarray(rows,dtype='<i8').tofile(a.out/'rows-aux.i64le')
np.asarray(rows[0],dtype='<i8').tofile(a.out/'row-aux.i64le')
for f in sorted(a.out.glob('*aux.i64le')): print(hashlib.sha256(f.read_bytes()).hexdigest(),f.name)

#!/usr/bin/env python3
"""Derive a single feature-chunk fixture for the wide floor component."""
import argparse,hashlib,math
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--residual',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
if hashlib.sha256(a.residual.read_bytes()).hexdigest()!='f61def46690eb258c3da7c0ec64590d5309f977ee5f6201107746bc38672f0a6': raise ValueError('unexpected fixture')
x=np.fromfile(a.residual,dtype='<i8').reshape(64,768);ns=[];ds=[]
for row in x:
 vals=[int(v) for v in row];mean=sum(vals)//768;v=[t-mean for t in vals]
 d=math.isqrt((sum(t*t for t in v)*100000+(768<<102))//(100000*768*(1<<24)))
 ns.extend(v[:256]);ds.extend([d]*256)
a.out.mkdir(parents=True,exist_ok=True)
np.asarray(ns,dtype='<i8').tofile(a.out/'numerator.i64le')
np.asarray(ds,dtype='<i8').tofile(a.out/'denominator.i64le')
for f in sorted(a.out.glob('*.i64le')): print(hashlib.sha256(f.read_bytes()).hexdigest(),f.name)

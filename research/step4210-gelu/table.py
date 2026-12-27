#!/usr/bin/env python3
"""Generate the selected table using outward-rounded arbitrary-precision intervals."""
import argparse,json,hashlib
from pathlib import Path
import mpmath as m
import numpy as np
p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
m.mp.dps=90;m.iv.dps=80
iv=m.iv;fi=12;fo=14;c=5*(1<<fi);values=[];margin=m.mpf(1)
for k in range(-c,c+1):
 if k==0:values.append(0);continue
 x=iv.mpf(k)/(1<<fi)
 t=iv.sqrt(2/iv.pi)*(x+iv.mpf(8943)/200000*x**3)
 # exp form, with no dependency on a float constant.
 e=iv.exp(2*t);y=x*e/(1+e)*(1<<fo)
 lo=m.mpf(y.a);hi=m.mpf(y.b)
 l=int(m.floor(lo+m.mpf('.5')));h=int(m.floor(hi+m.mpf('.5')))
 if l!=h:raise RuntimeError(f"uncertified rounding at {k}")
 values.append(l);margin=min(margin,lo-(l-m.mpf('.5')),(l+m.mpf('.5'))-hi)
assert values[0]==0 and values[-1]==5*(1<<fo)
a.out.mkdir(parents=True,exist_ok=True)
path=a.out/"gelu-new-q12-q14-c5.i64le";np.asarray(values,dtype="<i8").tofile(path)
(a.out/"table-certificate.json").write_text(json.dumps(dict(fin=fi,fout=fo,cutoff=5,entries=len(values),padded_domain=65536,method="mpmath.iv 80 decimal digits outward interval; both endpoints strictly in same rounding cell; zero handled exactly",minimum_rounding_cell_margin=str(margin),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),mpmath=m.__version__),indent=2)+"\n")
print((a.out/"table-certificate.json").read_text())


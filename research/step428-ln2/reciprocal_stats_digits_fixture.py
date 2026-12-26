"""Decompose saved real-row Q19 statistics for a standalone component."""
import argparse
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--stats',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();raw=a.stats.read_bytes();assert len(raw)==60*17*16
out=np.zeros((52,64),dtype='<i8');base=1<<20;selected=[1,5,6,7]+list(range(8,17));assert len(selected)==13
for row in range(60):
 vals=[int.from_bytes(raw[(row*17+k)*16:(row*17+k+1)*16],'little',signed=True) for k in range(17)]
 for j,k in enumerate(selected):
  v=vals[k];assert -(1<<63)<=v<(1<<63);out[j,row]=v;sign=-1 if v<0 else 1;mag=abs(v);assert mag<base**3
  for d in range(3):out[13+3*j+d,row]=sign*((mag>>(20*d))&(base-1))
a.out.write_bytes(out.tobytes());print('60 real rows; 13 signed aggregates with three limbs each; 4 zero padding rows')

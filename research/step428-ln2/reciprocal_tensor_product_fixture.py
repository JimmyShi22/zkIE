"""Build X, A and middle-limb split witnesses for Q19 component joining."""
import argparse
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--qr',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
x=np.fromfile(a.input,dtype='<i8').reshape(64,768);qr=np.fromfile(a.qr,dtype='<i8').reshape(20,64,256)
out=np.zeros((10,64,256),dtype='<i8')
for row in range(60):
 values=list(map(int,x[row]));mean=sum(values)//768
 for chunk in range(3):
  out[chunk,row,:]=x[row,chunk*256:(chunk+1)*256]
  middle=qr[6+chunk,row,:];out[4+chunk,row,:]=middle&((1<<12)-1);out[7+chunk,row,:]=middle>>12
 out[3,row,:]=mean
out[:,60:,:]=out[:,0:1,:];a.out.write_bytes(out.tobytes());print('60 real rows, 4 repeated rows; standalone product fixture')

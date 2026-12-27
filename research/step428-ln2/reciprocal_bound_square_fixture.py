"""Join saved bound and square fixtures on B²*S; component data only."""
import argparse
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--bound',type=Path,required=True);p.add_argument('--square',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
bound=np.fromfile(a.bound,dtype='<i8').reshape(138,256)[:,:64];square=np.fromfile(a.square,dtype='<i8').reshape(63,64).copy();square[:,60:]=square[:,0:1];base=1<<20
carries=np.zeros((10,64),dtype='<i8')
for row in range(64):
 left=list(map(int,bound[12:16,row]));right=list(map(int,bound[122:129,row]));out=list(map(int,square[40:52,row]));carry=0
 for col in range(11):
  total=carry+sum(left[i]*right[col-i] for i in range(4) if 0<=col-i<7);carry,digit=divmod(total,base);assert digit==out[col]
  if col<10:carries[col,row]=carry
 assert carry==0 and out[11]==0
result=np.concatenate([bound,square,carries]);assert result.shape==(211,64);a.out.write_bytes(result.tobytes());print('60 real rows, 4 repeated dummy rows; shared B², S and square-output limbs')

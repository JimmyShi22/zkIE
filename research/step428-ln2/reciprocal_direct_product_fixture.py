"""Q12 direct-product fixture; repeated padding is for component tests only."""
import argparse
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--qr',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
x=np.fromfile(a.input,dtype='<i8').reshape(64,768);qr=np.fromfile(a.qr,dtype='<i8').reshape(20,64,256);out=np.zeros((17,64,256),dtype='<i8');out[:12]=qr[:12]
for row in range(60):
 for k in range(3):out[12+k,row,:]=x[row,k*256:(k+1)*256]
 out[15,row,:]=sum(map(int,x[row]))//768;out[16,row,:]=int(qr[12,row,0])+(int(qr[13,row,0])<<20)
out[:,60:,:]=out[:,0:1,:];a.out.write_bytes(out.tobytes());print('60 real Q12 rows, four repeated component padding rows')

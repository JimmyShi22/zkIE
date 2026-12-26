"""Repeat first valid component row into four unused rows for joint tests."""
import argparse
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
data=np.fromfile(a.input,dtype='<i8').reshape(20,64,256).copy()
data[:,60:,:]=data[:,0:1,:]
a.out.write_bytes(data.tobytes());print('60 real rows; four repeated rows are not a Model mask test')

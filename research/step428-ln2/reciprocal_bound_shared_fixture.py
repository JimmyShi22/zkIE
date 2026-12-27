"""Join two real-row fixtures using one shared variance-limb identity."""
import argparse
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--adjacent',type=Path,required=True);p.add_argument('--variance',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
adj=np.fromfile(a.adjacent,dtype='<i8').reshape(122,256)
var=np.fromfile(a.variance,dtype='<i8').reshape(24,256)
assert np.array_equal(adj[4:12],var[8:16]),'variance limb mismatch'
out=np.concatenate([adj,var[:8],var[16:]],axis=0);assert out.shape==(138,256)
a.out.write_bytes(out.tobytes());print('60 real rows, shared variance limbs; component fixtures use repeated padding rows')

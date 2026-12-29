#!/usr/bin/env python3
"""Read .18 frozen hidden states; publish aggregate statistics, never tensors."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from rotation import rotate,quantize_units,stats

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--census',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    records=[];pins=[]
    for case in sorted(a.census.iterdir()):
        for path in sorted(case.glob('hidden-*.npy')):
            x=np.load(path,allow_pickle=False)
            r=rotate(x);q=quantize_units(r);back=rotate(r,inverse=True)
            records.append(dict(case=case.name,layer=int(path.stem.split('-')[1]),shape=list(x.shape),
                original=stats(x),rotated_q12=stats(q),
                norm_relative_error=float(np.max(np.abs(np.linalg.norm(r,axis=-1)-np.linalg.norm(x,axis=-1))/np.maximum(1,np.linalg.norm(x,axis=-1)))),
                inverse_max_error_units=float(np.max(np.abs(back-x))),
                quantized_inverse_max_error_units=float(np.max(np.abs(rotate(q,inverse=True)-x))),
                original_target_channels={str(c):dict(min=int(x[:,c].min()),max=int(x[:,c].max()),token0=int(x[0,c])) for c in [138,378,447]}))
            pins.append(dict(case=case.name,file=path.name,sha256=sha(path)))
    if not records:raise RuntimeError('no saved hidden states found')
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'frozen-rotation.json').write_text(json.dumps(dict(transform='Q3 tensor H256, nearest-even Q12 storage',records=records),indent=2)+'\n')
    (a.out/'frozen-pins.json').write_text(json.dumps(pins,indent=2)+'\n')
    print(json.dumps(dict(records=len(records),original_max=max(r['original']['abs_max'] for r in records),rotated_max=max(r['rotated_q12']['abs_max'] for r in records),original_bits=max(r['original']['signed_bits'] for r in records),rotated_bits=max(r['rotated_q12']['signed_bits'] for r in records))))
if __name__=='__main__':main()

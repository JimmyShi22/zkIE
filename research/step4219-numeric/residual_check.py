#!/usr/bin/env python3
"""Replay residual reorder arithmetic from preserved Block0 integer tensors."""
import argparse,json
from pathlib import Path
import numpy as np
from rotation import half_offset

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--residual',type=Path,required=True);p.add_argument('--shared',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    x=np.fromfile(a.input,dtype='<i8').reshape(512,768)[:500].astype(object)
    residual=np.fromfile(a.residual,dtype='<i8').reshape(512,768)[:500].astype(object)
    shared=np.fromfile(a.shared,dtype='<i8').reshape(512,768)[:500].astype(object)
    projection=residual-x*(1<<39)
    q=np.vectorize(lambda n:half_offset(n,39),otypes=[object])
    old=q(residual);new=x+q(projection)
    result=dict(elements=x.size,old_vs_saved_changes=int(np.count_nonzero(old!=shared)),
        reordered_changes=int(np.count_nonzero(old!=new)),
        projection_min=int(projection.min()),projection_max=int(projection.max()),
        residual_min=int(residual.min()),residual_max=int(residual.max()),
        derivation='projection recovered exactly from saved residual minus saved input *2^39; no new inference',
        arithmetic='Python unbounded integers; no field operations or proof changes')
    assert result['old_vs_saved_changes']==0 and result['reordered_changes']==0
    a.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()

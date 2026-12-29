#!/usr/bin/env python3
"""Coordinates from already saved hidden tensors; no inference rerun."""
import argparse,csv,json
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('--evidence',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rows=[]
    for summary in sorted((a.evidence/'census').glob('*/summary.json')):
        case=json.loads(summary.read_text())['case']
        for layer in range(12):
            x=np.load(summary.parent/('hidden-'+str(layer)+'.npy'))
            mi=np.unravel_index(np.argmin(x),x.shape);ma=np.unravel_index(np.argmax(x),x.shape)
            row=dict(case=case,layer=layer,min=int(x[mi]),min_token=int(mi[0]),min_channel=int(mi[1]),
                     max=int(x[ma]),max_token=int(ma[0]),max_channel=int(ma[1]))
            for b in [16,19,20,21,22,23,24,25,26,27]:
                bad=np.argwhere((x<-(1<<(b-1)))|(x>=(1<<(b-1))))
                row['outside_signed'+str(b)]=len(bad)
                row['first_bad_signed'+str(b)]='none' if len(bad)==0 else ':'.join(map(str,bad[0]))
            rows.append(row)
    with a.out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)

if __name__=='__main__':main()

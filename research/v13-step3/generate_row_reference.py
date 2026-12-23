#!/usr/bin/env python3
"""Independent exact-integer reference for the 256-item proof fixture."""
from pathlib import Path
import json
table=Path("research/v13-step3/results/table-a4-b22.u64le").read_bytes()
entries=[int.from_bytes(table[i:i+8],"little") for i in range(0,len(table),8)]
scale=1<<23
x=[-i*scale+123 for i in range(256)]
def rne(n,d):
    q,r=divmod(n,d)
    return q+(r>d-r or (r==d-r and q%2!=0))
z=[v-max(x) for v in x]
k=[rne(v,scale) for v in z]
t=[entries[v+255] for v in k]
a=sum(t)
y=[rne(v*(1<<22),a) for v in t]
Path("research/v13-step3/results/row-reference.json").write_text(json.dumps(dict(x=x,k=k,t=t,a=a,y=y),indent=2)+"\n")

# A second fixture puts four values into the certified zero-tail branch.
tail_x=[-(i if i<252 else i+4)*scale+123 for i in range(256)]
tail_z=[v-max(tail_x) for v in tail_x]
tail_k=[rne(v,scale) for v in tail_z]
tail_t=[entries[v+255] if -255<=v<=0 else 0 for v in tail_k]
tail_a=sum(tail_t)
tail_y=[rne(v*(1<<22),tail_a) for v in tail_t]
Path("research/v13-step3/results/attention-tail-reference-y.txt").write_text("".join(str(v)+"\n" for v in tail_y))
# Prefix causal row: padded keys do not contribute to the sum.
mask_x=tail_x[:128]
mask_z=[v-max(mask_x) for v in mask_x]
mask_k=[rne(v,scale) for v in mask_z]
mask_t=[entries[v+255] if -255<=v<=0 else 0 for v in mask_k]
mask_a=sum(mask_t)
mask_y=[rne(v*(1<<22),mask_a) for v in mask_t]+[0]*128
Path("research/v13-step3/results/attention-mask128-reference-y.txt").write_text("".join(str(v)+"\n" for v in mask_y))

"""Independent integer comparison to the archived signed-table baseline."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument("--old-table",type=Path,required=True);p.add_argument("--input",type=Path,required=True);p.add_argument("--old-output",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
cut=5<<12;scale=4
old=np.fromfile(a.old_table,dtype="<i8");assert len(old)==2*cut+1
i=np.arange(cut+1,dtype=np.int64);correction=old[cut:]-scale*i
assert correction[0]==correction[-1]==0
grid=np.arange(-cut,cut+1,dtype=np.int64)
restored=scale*np.maximum(grid,0)+correction[np.abs(grid)]
assert np.array_equal(restored,old)
x=np.fromfile(a.input,dtype="<i8")
q,r=np.divmod(x,1<<12);q=q+((r>2048)|((r==2048)&((q%2)==1))).astype(np.int64)
output=scale*np.maximum(q,0)+correction[np.minimum(np.abs(q),cut)]
baseline=np.fromfile(a.old_output,dtype="<i8");assert np.array_equal(output,baseline)
a.out.mkdir(parents=True,exist_ok=True)
table=a.out/"gelu-correction-q12-q14-c5.i64le";correction.astype("<i8").tofile(table)
output.astype("<i8").tofile(a.out/"output-q14.i64le")
obj=dict(grid_compared=len(grid),real_elements=len(output),valid_elements=60*3072,padding_elements=4*3072,
 identical=True,table_entries=len(correction),table_domain=32768,table_variables=15,raw_field_bytes=32768*8,
 table_sha256=hashlib.sha256(table.read_bytes()).hexdigest(),output_sha256=hashlib.sha256(output.astype("<i8").tobytes()).hexdigest(),
 source_table_sha256=hashlib.sha256(a.old_table.read_bytes()).hexdigest(),
 rounding="signed Euclidean quotient; nearest even, ties use quotient parity",
 note="No new floating/native reconstruction; output is byte-identical to archived independent reference.")
(a.out/"comparison.json").write_text(json.dumps(obj,indent=2)+"\n");print(json.dumps(obj,indent=2))

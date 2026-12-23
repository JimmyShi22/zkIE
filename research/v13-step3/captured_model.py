#!/usr/bin/env python3
"""One captured FP32 score row, offline 1D model and same-forward V comparison."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
import argparse,hashlib,json,subprocess
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
p.add_argument("--capture",type=Path,required=True);p.add_argument("--case",required=True)
p.add_argument("--layer",type=int,default=0);p.add_argument("--head",type=int,default=0)
p.add_argument("--row",type=int,default=255);p.add_argument("--component",type=int,default=0)
p.add_argument("--binary",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
def sha(path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for part in iter(lambda:f.read(1048576),b""):h.update(part)
 return h.hexdigest()
manifest=json.loads((a.capture/"manifest.json").read_text())
case=next(c for c in manifest["cases"] if c["name"]==a.case and c["split"]=="validation")
if not 0<=a.row<256:raise ValueError("row must be between 0 and 255")
valid=a.row+1
path=a.capture/case["path"]
if sha(path)!=case["sha256"]:raise ValueError("capture hash")
n=case["length"]
with np.load(path) as d:
 x=d[f"layer{a.layer}.softmax.input"][0,a.head,a.row,:valid].astype(np.float64)
 prob=d[f"layer{a.layer}.softmax.output"][0,a.head,a.row,:valid].astype(np.float64)
 v=d[f"layer{a.layer}.attn.c_attn.v"].reshape(1,n,12,64)[0,:valid,a.head,a.component].astype(np.float64)
q=np.rint(np.ldexp(x,27)).astype(np.int64);vq=np.rint(np.ldexp(v,12)).astype(np.int64)
if np.max(np.abs(q))>=2**35 or np.max(np.abs(vq))>=2**15:raise ValueError("fixture out of static range")
input_path=a.output/"input.txt"
input_path.write_text(str(valid)+"\n"+"".join(f"{int(x)}\n" for x in np.concatenate([np.pad(q,(0,256-valid)),np.pad(vq,(0,256-valid))])))
proc=subprocess.run([str(a.binary),str(input_path)],capture_output=True,text=True,check=True)
(a.output/"model-output.txt").write_text(proc.stdout)
lines={line.split(" ",1)[0]:line.split(" ",1)[1] for line in proc.stdout.splitlines()}
y=np.array([int(z) for z in lines["y"].split(",")],dtype=np.int64)
def rne(n,d):
 q,r=divmod(int(n),int(d));return q+(r>d-r or (r==d-r and q%2!=0))
raw=Path("research/v13-step3/results/table-a4-b22.u64le").read_bytes()
tab=[int.from_bytes(raw[i:i+8],"little") for i in range(0,len(raw),8)]
z=q-int(q.max());k=[rne(v,1<<23) for v in z]
t=[tab[v+255] if -255<=v<=0 else 0 if v<=-256 else (_ for _ in ()).throw(ValueError("index")) for v in k]
A=sum(t);reference=np.array([rne(v*(1<<22),A) for v in t]+[0]*(256-valid),dtype=np.int64)
bad=np.flatnonzero(y!=reference)
native_y=y[:valid]/(2**22)
native_attention=float(prob@v)
replacement_attention=int(lines["attention"])/(2**34)
result=dict(case=a.case,layer=a.layer,head=a.head,row=a.row,valid=valid,value_component=a.component,
 capture_sha256=case["sha256"],manifest_sha256=sha(a.capture/"manifest.json"),
 input_sha256=sha(input_path),binary_sha256=sha(a.binary),
 score_source="same-forward native FP32 Softmax input, quantized and treated as 1D static model key; QK is not reconstructed",
 probability_source="same-forward native FP32 Softmax output",
 value_source="same-forward native FP32 V, RNE quantized to 12 fraction bits",
 attention_reference="offline float64 reconstruction of captured P times captured V, not a native kernel capture",
 integer_mismatch_count=int(len(bad)),integer_mismatch_indices=bad.tolist(),
 prob_max_abs=float(np.abs(native_y-prob).max()),prob_mean_abs=float(np.abs(native_y-prob).mean()),
 row_l1=float(np.abs(native_y-prob).sum()),row_sum_deviation=float(abs(native_y.sum()-1)),
 native_attention=native_attention,quantized_attention=replacement_attention,
 attention_abs_error=abs(native_attention-replacement_attention),
 zero_tail_count=sum(v<=-256 for v in k),times_ns=lines["times_ns"],proof_bytes=int(lines["proof_bytes"]),peak=lines["peak"])
(a.output/"result.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
if len(bad):raise SystemExit("integer mismatch")

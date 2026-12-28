"""Recompute inference-only Softmax chunk inputs from pinned Score/table files.

This experiment does not establish a proof relation or serve as an oracle for
security; output is compared with the independently saved integer probability.
"""
import argparse
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser()
p.add_argument("--score",required=True)
p.add_argument("--probability",required=True)
p.add_argument("--table",required=True)
p.add_argument("--tokens",type=int,required=True)
p.add_argument("--length",type=int,required=True)
p.add_argument("--out",required=True)
args=p.parse_args()
t=args.tokens
length=args.length
k=12<<14
step=1<<37
half=step//2
bound=1<<62
table=np.fromfile(args.table,dtype="<i8")
assert len(table)==k+1 and table[0]==0 and table[-1]==32768
scores=np.fromfile(args.score,dtype="<i8").reshape(12,t,t)
expected=np.fromfile(args.probability,dtype="<i8").reshape(12,t,t)
index=np.zeros((16,t,t),dtype="<i8")
remainder=np.zeros((16,t,t),dtype="<i8")
tail_low=np.zeros((16,t,t),dtype="<i8")
out=np.zeros((12,t,t),dtype="<i8")
cs=np.full((12,t),-bound,dtype="<i8")
for h in range(12):
 for row in range(t):
  if row>=length: continue
  x=scores[h,row,:row+1]
  maximum=int(np.max(x))
  def sum_at(offset):
   q=(x-maximum-offset*step+half)//step
   return int(table[np.clip(q+k,0,k)].sum())
  assert sum_at(k)<=32768
  lo,hi=0,k
  while lo<hi:
   m=(lo+hi)//2
   if sum_at(m)<=32768: hi=m
   else: lo=m+1
  c=maximum+lo*step
  cs[h,row]=c
  out[h,row,:row+1]=table[np.clip((x-c+half)//step+k,0,k)]
assert np.array_equal(out,expected), f"probability mismatch {np.count_nonzero(out!=expected)}"
for h in range(12):
 for row in range(t):
  x=np.full(t,-bound,dtype="<i8")
  if row<length: x[:row+1]=scores[h,row,:row+1]
  c=int(cs[h,row]); q=(x-c+half)//step
  idx=np.maximum(q+k,0)
  tail=np.maximum(-q-k,0)
  rem=(x-c+half)%step
  index[h,row,:]=idx
  remainder[h,row,:]=rem
  tail_low[h,row,:]=tail% (1<<25)
  assert np.all(idx<=k) and np.all((idx==0)|(tail==0))
  assert np.all((idx!=k)|(rem<=half))
outdir=Path(args.out);outdir.mkdir(parents=True,exist_ok=True)
for name,x in (("index",index),("remainder",remainder),("tail-low",tail_low),("row-c",cs)):
 x.tofile(outdir/(name+".i64le"))
print(f"tokens={t} length={length} input_entries={12*t*t} padded_query_entries={16*t*t} probability_equal={out.size}")

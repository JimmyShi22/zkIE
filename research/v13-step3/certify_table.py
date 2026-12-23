#!/usr/bin/env python3
"""Directed interval audit for the example EXP table; not a proof-system check."""
import argparse,hashlib,json,math
from fractions import Fraction
from pathlib import Path
import mpmath as mp
import numpy as np
p=argparse.ArgumentParser()
p.add_argument("--output",type=Path,required=True)
p.add_argument("--a",type=int,default=8)
p.add_argument("--b",type=int,default=22)
args=p.parse_args()
args.output.mkdir(parents=True,exist_ok=False)
a,b=args.a,args.b
if not (0<=a<=16 and 0<=b<=40):raise ValueError("unsupported precision")
k0=math.floor(-(2**a)*(b+1)*math.log(2))
ks=np.arange(k0+1,1,dtype=np.int64)
table=np.rint(np.exp(ks.astype(np.float64)/(2**a))*(2**b)).astype("<u8")
mp.iv.dps=80
def bounds(k):
    v=mp.iv.exp(mp.iv.mpf(int(k))/(2**a))*(2**b)
    ln,ld=mp.libmp.to_rational(v._mpi_[0])
    un,ud=mp.libmp.to_rational(v._mpi_[1])
    return Fraction(ln,ld),Fraction(un,ud)
min_margin=None;min_k=None
for k,t in zip(ks,table):
    lo,hi=bounds(k);t=int(t)
    margin=min(lo-Fraction(2*t-1,2),Fraction(2*t+1,2)-hi)
    if margin<=0:raise SystemExit(f"uncertified {k}: {lo}..{hi}, {t}")
    if min_margin is None or margin<min_margin:min_margin=margin;min_k=int(k)
tail_lo,tail_hi=bounds(k0)
next_lo,next_hi=bounds(k0+1)
if not tail_hi<Fraction(1,2)<next_lo:raise SystemExit("cutoff not isolated")
raw=table.tobytes()
(args.output/"table.u64le").write_bytes(raw)
result=dict(a=a,b=b,cutoff=k0,count=len(table),table_sha256=hashlib.sha256(raw).hexdigest(),
 precision_decimal=mp.iv.dps,checked_entries=len(table),minimum_rounding_margin_index=min_k,
 minimum_rounding_margin_numerator=str(min_margin.numerator),
 minimum_rounding_margin_denominator=str(min_margin.denominator),
 zero_cutoff_check="upper(exp(k0/2^a)*2^b) < 1/2 < lower(exp((k0+1)/2^a)*2^b)",
 method="mpmath.iv outward intervals, exact rational comparison; implementation is not externally audited",
 excluded="no authentication, lookup proof, range proof, or production verification")
(args.output/"certificate.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps({k:result[k] for k in ("cutoff","count","table_sha256","minimum_rounding_margin_index")}))

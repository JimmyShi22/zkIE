#!/usr/bin/env python3
"""Export the native 64-token LN1 capture as independent Q12 test fixtures."""
import argparse, hashlib, json, sys
from fractions import Fraction
from pathlib import Path
import numpy as np
from safetensors import safe_open
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "step421-ln1"))
from numeric_reference import reference, digest, WEIGHT_SHA

p=argparse.ArgumentParser()
p.add_argument("--capture", type=Path, required=True)
p.add_argument("--snapshot", type=Path, required=True)
p.add_argument("--fixture", type=Path, required=True)
p.add_argument("--metrics", type=Path, required=True)
a=p.parse_args()
if digest(a.snapshot/"model.safetensors") != WEIGHT_SHA: raise ValueError("unexpected GPT-2 weights")
eps=Fraction(str(json.loads((a.snapshot/"config.json").read_text())["layer_norm_epsilon"]))
with safe_open(a.snapshot/"model.safetensors",framework="np") as f:
 g=f.get_tensor("h.0.ln_1.weight"); b=f.get_tensor("h.0.ln_1.bias")
d=np.load(a.capture); x=d["layer0.ln1.input"][0]; native=d["layer0.ln1.output"][0]
if x.shape != (64,768) or native.shape != x.shape: raise ValueError("native shape")
rows=[reference(row,g,b,eps,12,12,12,12) for row in x]
fixture={"capture_sha256":digest(a.capture),"bits":12,"G":rows[0]["G"],"beta":rows[0]["beta"],"X":[r["X"] for r in rows],"Y":[r["Y"] for r in rows],"A":[r["A"] for r in rows],"B":[r["B"] for r in rows]}
a.fixture.write_text(json.dumps(fixture,separators=(",",":"))+"\n")
metrics=[]
for n in (2,16,32,64):
 err=np.abs(np.asarray(fixture["Y"][:n],dtype=np.float64)/4096-native[:n])
 metrics.append({"tokens":n,"max_abs":float(err.max()),"mean_abs":float(err.mean()),"p99_abs":float(np.quantile(err,0.99)),"p999_abs":float(np.quantile(err,0.999))})
a.metrics.write_text(json.dumps({"capture_sha256":digest(a.capture),"weight_sha256":WEIGHT_SHA,"fixture_sha256":digest(a.fixture),"precision_bits":12,"metrics":metrics},indent=2)+"\n")

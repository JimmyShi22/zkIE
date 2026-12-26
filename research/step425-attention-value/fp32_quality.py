#!/usr/bin/env python3
"""Offline PyTorch FP32 attention using same-forward-pass captured native QKV."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import torch

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def metrics(a):
    x=np.abs(np.asarray(a,dtype=np.float64)).ravel()
    return {"max_abs":float(x.max()),"mean_abs":float(x.mean()),
            "p99_abs":float(np.quantile(x,.99)),"p999_abs":float(np.quantile(x,.999))}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--native-qkv",type=Path,required=True)
    p.add_argument("--integer-qkv",type=Path,required=True)
    p.add_argument("--probabilities",type=Path,required=True)
    p.add_argument("--integer-output",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    with np.load(a.native_qkv,allow_pickle=False) as z:
        native=z["native_Y"].copy()
        input_digest=hashlib.sha256(np.asarray(z["X"],dtype="<i8").tobytes()).hexdigest()
    if native.shape != (64,2304) or input_digest != "b9dc11db40a6273f6a6bbba0f3fed236e823f33828e84d4eff69eab82df84ef1":
        raise ValueError("native QKV source mismatch")
    qi=np.fromfile(a.integer_qkv,dtype="<i8").reshape(60,2304)
    pq=np.fromfile(a.probabilities,dtype="<i8").reshape(12,60,60)
    oi=np.fromfile(a.integer_output,dtype="<i8").reshape(12,64,64)[:,:60,:]
    native=torch.from_numpy(native[:60])
    q,k,v=(native[:,i*768:(i+1)*768].reshape(60,12,64).permute(1,0,2) for i in range(3))
    with torch.no_grad():
        scores=torch.bmm(q,k.transpose(1,2))*(1.0/8.0)
        mask=torch.triu(torch.ones((60,60),dtype=torch.bool),diagonal=1)
        pn=torch.softmax(scores.masked_fill(mask,float("-inf")),dim=-1)
        on=torch.bmm(pn,v)
        pqt=torch.from_numpy(pq).to(torch.float64)/(1<<20)
        vqt=torch.from_numpy(qi[:,1536:].copy()).reshape(60,12,64).permute(1,0,2).to(torch.float64)/(1<<24)
        high=torch.bmm(pqt,vqt)
        quantized_fp32=torch.bmm(pqt.to(torch.float32),vqt.to(torch.float32))
        out=torch.from_numpy(oi.copy()).to(torch.float64)/(1<<44)
    up=high-on.to(torch.float64)
    local=out-high
    end=out-on.to(torch.float64)
    report={"scope":"Native FP32 QKV captured in the same GPT-2 forward pass; FP32 scores, causal Softmax and attention-value were rerun offline with PyTorch CPU from that capture. These outputs are not same-pass native Softmax/attention captures and are not asserted bit-exact to the original inference.",
      "torch_version":torch.__version__,"threads":1,"length":60,"heads":12,"features":64,
      "valid_probability_elements":12*60*61//2,
      "sha256":{x.name:sha(x) for x in [a.native_qkv,a.integer_qkv,a.probabilities,a.integer_output]},
      "probability_vs_offline_fp32":metrics((pqt.numpy()-pn.numpy())[:,np.tril(np.ones((60,60),dtype=bool))]),
      "upstream_vs_offline_fp32":metrics(up.numpy()),
      "attention_value_added_vs_float64_same_inputs":metrics(local.numpy()),
      "q44_vs_fp32_matmul_same_quantized_inputs":metrics((out-quantized_fp32.to(torch.float64)).numpy()),
      "end_to_end_vs_offline_fp32":metrics(end.numpy())}
    a.out.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()

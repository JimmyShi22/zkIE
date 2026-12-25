#!/usr/bin/env python3
"""Offline GPT-2 LN1 + fused QKV calibration; native arrays are never witnesses."""
import argparse, hashlib, json, sys
from fractions import Fraction
from pathlib import Path
import numpy as np
from safetensors import safe_open

EXPECTED_WEIGHT = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
EXPECTED_VALIDATION = "d92acb6c0d6a53db8f963ddc676ec33ff3c84354f1d78f1f4e1b1fe8c3cc9ec5"
def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1048576),b""):
            h.update(block)
    return h.hexdigest()
def stats(x):
    x=np.asarray(x)
    return {"min":float(np.min(x)),"max":float(np.max(x)),"max_abs":float(np.max(np.abs(x))),"mean_abs":float(np.mean(np.abs(x))),"p99_abs":float(np.quantile(np.abs(x),0.99)),"p999_abs":float(np.quantile(np.abs(x),0.999))}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--calibration",type=Path,required=True)
    p.add_argument("--validation",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if sha(a.weights)!=EXPECTED_WEIGHT or sha(a.validation)!=EXPECTED_VALIDATION:
        raise ValueError("source digest mismatch")
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"step421-ln1"))
    from numeric_reference import reference
    with safe_open(a.weights,framework="np") as f:
        gamma=f.get_tensor("h.0.ln_1.weight")
        beta=f.get_tensor("h.0.ln_1.bias")
        weight=f.get_tensor("h.0.attn.c_attn.weight")
        bias=f.get_tensor("h.0.attn.c_attn.bias")
    if weight.shape!=(768,2304) or bias.shape!=(2304,):
        raise ValueError("unexpected GPT-2 projection shape")
    fixture=json.loads((Path(__file__).resolve().parents[2]/"models/gpt2-124m-block/tests/fixtures/batch64-q12.json").read_text())
    result={"weight_sha256":sha(a.weights),"validation_sha256":sha(a.validation),"calibration_sha256":sha(a.calibration),"weight_shape":list(weight.shape),"bias_shape":list(bias.shape),"data":{}}
    a.out.mkdir(parents=True,exist_ok=True)
    for split,path in [("calibration",a.calibration),("validation",a.validation)]:
        with np.load(path) as cap:
            x=cap["layer0.ln1.input"][0]
            native_h=cap["layer0.ln1.output"][0]
            native_input=cap["layer0.attn.c_attn.input"][0]
            native_out=cap["layer0.attn.c_attn.output"][0]
        if x.shape!=(64,768) or native_out.shape!=(64,2304):
            raise ValueError("capture shape")
        if not np.array_equal(native_h,native_input):
            raise ValueError("native LN-QKV connection")
        rows=[reference(row,gamma,beta,Fraction(1,100000),12,12,12,12) for row in x]
        h=np.array([r["Y"] for r in rows],dtype=np.int64)
        xx=np.array([r["X"] for r in rows],dtype=np.int64)
        if split=="validation" and (not np.array_equal(h,fixture["Y"]) or not np.array_equal(xx,fixture["X"])):
            raise ValueError("existing LN fixture mismatch")
        split_result={"native_h":stats(native_h),"native_qkv":stats(native_out),"integer_h":stats(h),"candidates":{}}
        for bits in [8,10,12,14]:
            scale=1<<bits
            wq=np.rint(weight.astype(np.float64)*scale).astype(np.int64)
            bq=np.rint(bias.astype(np.float64)*4096).astype(np.int64)
            acc=h@wq
            out=np.floor_divide(acc,scale)+bq
            err=out.astype(np.float64)/4096-native_out.astype(np.float64)
            split_result["candidates"][str(bits)]={"weight_integer":stats(wq),"bias_integer":stats(bq),"accumulator":stats(acc),"output_integer":stats(out),"absolute_error":stats(err)}
            if bits==12:
                np.savez_compressed(a.out/(split+"-q12.npz"),X=xx,H=h,W=wq,B=bq,ACC=acc,Y=out,native_H=native_h,native_Y=native_out)
                for key,value in [("X",xx),("H",h),("W",wq),("B",bq),("ACC",acc),("Y",out)]:
                    data_path=a.out/(split+"-"+key+".i64le")
                    np.asarray(value,dtype="<i8").tofile(data_path)
                    result[split+"-"+key+".i64le_sha256"]=sha(data_path)
        result["data"][split]=split_result
    result["native_weight"]=stats(weight)
    result["native_bias"]=stats(bias)
    for name in ["calibration-q12.npz","validation-q12.npz"]:
        result[name+"_sha256"]=sha(a.out/name)
    (a.out/"calibration.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
if __name__=="__main__":
    main()

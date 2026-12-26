#!/usr/bin/env python3
"""Offline quality comparison using captured native FP32 QKV, not native Softmax."""
import argparse, array, hashlib, json, math, struct, zipfile
from pathlib import Path

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read_i64(p):
    out = array.array("q")
    out.frombytes(p.read_bytes())
    return out
def npy_f32_from_zip(p, key):
    with zipfile.ZipFile(p) as z:
        data = z.read(key + ".npy")
    if data[:6] != b"\x93NUMPY" or data[6] != 1:
        raise ValueError("unsupported npy format")
    header_len = struct.unpack_from("<H", data, 8)[0]
    header = data[10:10+header_len].decode("latin1")
    if "'<f4'" not in header or "False" not in header:
        raise ValueError("expected contiguous little endian f32")
    return struct.unpack_from("<" + "f" * ((len(data)-10-header_len)//4), data, 10+header_len)
def stats(values):
    x = sorted(abs(v) for v in values)
    def quantile(q): return x[min(len(x)-1, math.ceil(q * len(x))-1)]
    return {"max_abs":x[-1], "mean_abs":sum(x)/len(x), "p99_abs":quantile(.99), "p999_abs":quantile(.999)}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--native-qkv",type=Path,required=True)
    p.add_argument("--integer-qkv",type=Path,required=True)
    p.add_argument("--probabilities",type=Path,required=True)
    p.add_argument("--integer-output",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    native=npy_f32_from_zip(a.native_qkv,"native_Y")
    qkv=read_i64(a.integer_qkv); probs=read_i64(a.probabilities); output=read_i64(a.integer_output)
    h,n,d,cap=12,60,64,64
    if len(native)!=64*2304 or len(qkv)!=n*2304 or len(probs)!=h*n*n or len(output)!=h*cap*d:
        raise ValueError("input shapes")
    upstream=[]; local=[]; end=[]; probability=[]
    for head in range(h):
        for i in range(n):
            scores=[sum(float(native[i*2304+head*d+k])*float(native[j*2304+768+head*d+k])
                        for k in range(d))/8.0 for j in range(i+1)]
            maximum=max(scores)
            exp=[math.exp(x-maximum) for x in scores]
            den=sum(exp)
            pn=[x/den for x in exp]
            pq=[probs[(head*n+i)*n+j]/(1<<20) for j in range(i+1)]
            probability.extend(x-y for x,y in zip(pq,pn))
            for f in range(d):
                vn=[float(native[j*2304+1536+head*d+f]) for j in range(i+1)]
                vq=[qkv[j*2304+1536+head*d+f]/(1<<24) for j in range(i+1)]
                native_rebuilt=sum(x*y for x,y in zip(pn,vn))
                same_quantized=sum(x*y for x,y in zip(pq,vq))
                exact=output[(head*cap+i)*d+f]/(1<<44)
                upstream.append(same_quantized-native_rebuilt)
                local.append(exact-same_quantized)
                end.append(exact-native_rebuilt)
    report={"scope":"Native FP32 QKV captured from same forward pass; scores, Softmax and Attention x V reconstructed offline in float64. Not a native Softmax or AV capture, and not bit exact.",
            "length":n,"heads":h,"features":d,
            "sha256":{str(x.name):digest(x) for x in [a.native_qkv,a.integer_qkv,a.probabilities,a.integer_output]},
            "probability_error_vs_reconstructed_native":stats(probability),
            "upstream_error":stats(upstream),"attention_value_added_error":stats(local),
            "end_to_end_error":stats(end)}
    a.out.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
if __name__=="__main__":
    main()

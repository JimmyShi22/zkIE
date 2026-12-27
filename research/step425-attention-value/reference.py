#!/usr/bin/env python3
"""Independent integer Attention × V from the previous unpadded reference artifacts."""
import argparse
from array import array
import hashlib
import json
from pathlib import Path
import sys

def load(path):
    a = array("q")
    a.frombytes(path.read_bytes())
    if sys.byteorder != "little":
        a.byteswap()
    return a

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--probabilities", type=Path, required=True,
                   help="unpadded P, [heads,length,length], signed i64 LE")
    p.add_argument("--qkv", type=Path, required=True,
                   help="unpadded fused QKV, [length,3*heads*features], i64 LE")
    p.add_argument("--heads", type=int, default=12)
    p.add_argument("--features", type=int, default=64)
    p.add_argument("--length", type=int, default=60)
    p.add_argument("--capacity", type=int, help="pad output token axis to this capacity")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    h, d, n = a.heads, a.features, a.length
    cap = a.capacity if a.capacity is not None else n
    if cap < n:
        raise ValueError("capacity below length")
    if min(h,d,n) <= 0:
        raise ValueError("non-positive shape")
    probability, qkv = load(a.probabilities), load(a.qkv)
    if len(probability) != h*n*n or len(qkv) != n*3*h*d:
        raise ValueError("shape")
    if any(probability[(head*n+i)*n+j] != 0 for head in range(h)
           for i in range(n) for j in range(i+1,n)):
        raise ValueError("causal mask")
    output = [0] * (h * cap * d)
    for head in range(h):
        for i in range(n):
            for feature in range(d):
                value = sum(probability[(head*n+i)*n+j] *
                            qkv[j*3*h*d+2*h*d+head*d+feature]
                            for j in range(n))
                if not -(1 << 63) <= value < (1 << 63):
                    raise ValueError("i64 output overflow")
                output[(head * cap + i) * d + feature] = value
    encoded = array("q", output)
    if sys.byteorder != "little":
        encoded.byteswap()
    a.out.write_bytes(encoded.tobytes())
    print(json.dumps({"shape": [h,cap,d], "length": n, "fraction_bits": 44,
                      "probability_sha256": hashlib.sha256(a.probabilities.read_bytes()).hexdigest(),
                      "qkv_sha256": hashlib.sha256(a.qkv.read_bytes()).hexdigest(),
                      "output_sha256": hashlib.sha256(a.out.read_bytes()).hexdigest(),
                      "output_min": min(output), "output_max": max(output)}))

if __name__ == "__main__":
    main()

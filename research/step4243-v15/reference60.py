#!/usr/bin/env python3
"""Independent integer Softmax on an unpadded 60-token prefix of captured scores."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

SCORE_SHA = "1f790f72d24afffd96b396b105c5d20138c28cd52b79a05f051f2fde00562503"
TABLE_SHA = "8418ce9061aec687d30340410940565b60dce197c369d262dcba4c2c238d74b2"
H, L, T, F = 12, 60, 64, 14

def read(path):
    data = path.read_bytes()
    if len(data) % 8: raise ValueError("integer input size")
    return struct.unpack("<" + "q" * (len(data) // 8), data)
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def rne(x, shift):
    q, r = divmod(x, 1 << shift)
    half = 1 << (shift - 1)
    return q + (r > half or (r == half and q & 1 != 0))
def write(path, values): path.write_bytes(struct.pack("<" + "q" * len(values), *values))

def main():
    a = argparse.ArgumentParser()
    a.add_argument("--scores", type=Path, required=True)
    a.add_argument("--table", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    args = a.parse_args()
    if digest(args.scores) != SCORE_SHA or digest(args.table) != TABLE_SHA: raise ValueError("fixture hash mismatch")
    scores, table = read(args.scores), read(args.table)
    if len(scores) != H*T*T or len(table) != (16 << F) + 1: raise ValueError("fixture shape")
    step = 1 << (51-F); cutoff = -(16 << F); one = 1 << 20
    compact = [0] * (H*L*L); padded = [0] * (H*T*T); cs=[]
    for h in range(H):
        for i in range(L):
            xs = [scores[(h*T+i)*T+j] for j in range(i+1)]
            maximum = max(xs)
            def value(x, c):
                k = rne(x-c,51-F)
                if k > 0: raise ValueError("positive index")
                return 0 if k < cutoff else table[k-cutoff]
            def total(q): return sum(value(x, maximum+q*step) for x in xs)
            lo, hi = 0, 16 << F
            if total(hi) > one: raise ValueError("search upper")
            while lo < hi:
                mid=(lo+hi)//2
                if total(mid) <= one: hi=mid
                else: lo=mid+1
            c=maximum+lo*step
            if one-total(lo) > ((1 << (21-F))+T): raise ValueError("row tolerance")
            cs.append(c)
            for j,x in enumerate(xs):
                p=value(x,c)
                compact[(h*L+i)*L+j]=p
                padded[(h*T+i)*T+j]=p
    args.out.mkdir(parents=True,exist_ok=True)
    write(args.out/"reference60.i64le",compact)
    write(args.out/"reference60-padded.i64le",padded)
    write(args.out/"reference60-c.i64le",cs)
    result={"score_sha256":SCORE_SHA,"table_sha256":TABLE_SHA,"valid_tokens":L,"capacity":T,"heads":H,
            "valid":H*L*(L+1)//2,"future":H*(L*L-L*(L+1)//2),"padding":H*(T*T-L*L),
            "output_compact_sha256":digest(args.out/"reference60.i64le"),"output_padded_sha256":digest(args.out/"reference60-padded.i64le"),"c_sha256":digest(args.out/"reference60-c.i64le")}
    (args.out/"reference60.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
if __name__ == "__main__": main()

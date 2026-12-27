#!/usr/bin/env python3
"""Independent, unpadded 60-row integer LN -> QKV -> score -> Softmax."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from array import array
import sys

HASHES = {
    "validation-X.i64le": "b9dc11db40a6273f6a6bbba0f3fed236e823f33828e84d4eff69eab82df84ef1",
    "validation-W.i64le": "272098f0664c96cddae89e138003ea7844b3d2a5b791830b8d1a142167d71fee",
    "validation-B.i64le": "5a56aaedc6b66893d3c86bfe9db916aca43863cc8798976db8d6523bfe66ffd6",
}
LN_SHA = "beb01b0bc497665c0acec87549d3d9aee9fbcc0c4a9c1ce7ef5d768adeedd9b9"
SCORE_SHA = "1f790f72d24afffd96b396b105c5d20138c28cd52b79a05f051f2fde00562503"
TABLE_SHA = "8418ce9061aec687d30340410940565b60dce197c369d262dcba4c2c238d74b2"
H, L, T, F = 12, 60, 64, 14

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"fixture hash mismatch: {path.name}")

def rne(x, shift):
    q, r = divmod(int(x), 1 << shift)
    half = 1 << (shift - 1)
    return q + (r > half or (r == half and q % 2 == 1))

def read(path):
    out = array("q")
    out.frombytes(path.read_bytes())
    if sys.byteorder != "little": out.byteswap()
    return out

def write(path, values):
    out = array("q", values)
    if sys.byteorder != "little": out.byteswap()
    path.write_bytes(out.tobytes())

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--qkv-dir", type=Path, required=True)
    p.add_argument("--ln-fixture", type=Path, required=True)
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--scores", type=Path, help="optional captured 64-row score cross-check")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    for name, expected in HASHES.items():
        checked(a.qkv_dir / name, expected)
    checked(a.ln_fixture, LN_SHA)
    checked(a.table, TABLE_SHA)
    if a.scores:
        checked(a.scores, SCORE_SHA)
    raw_x = read(a.qkv_dir / "validation-X.i64le")
    w = read(a.qkv_dir / "validation-W.i64le")
    bias = read(a.qkv_dir / "validation-B.i64le")
    if len(raw_x) != 64 * 768 or len(w) != 768 * 2304:
        raise ValueError("fixture shape")
    fixture = json.loads(a.ln_fixture.read_text())
    gamma = [int(v) for v in fixture["G"]]
    beta = [int(v) for v in fixture["beta"]]
    if len(gamma) != 768 or len(beta) != 768 or len(bias) != 2304:
        raise ValueError("fixture shape")
    hidden = []
    for i in range(L):
        row = raw_x[i*768:(i+1)*768]
        mean = sum(row) // 768
        delta = [v - mean for v in row]
        q = sum(v * v for v in delta) + 128849
        scale = 464943848 // max(math.isqrt(q) + 1, 64)
        if scale <= 0:
            raise ValueError("invalid LN scale")
        z = [v * scale // 4096 for v in delta]
        hidden.append([(v * g // 4096) + b for v, g, b in zip(z, gamma, beta)])
    max_h = max(abs(v) for row in hidden for v in row)
    max_w = max(abs(v) for v in w)
    max_b = max(abs(v) for v in bias)
    if 768 * max_h * max_w + max_b * 4096 > (1 << 63) - 1:
        raise ValueError("QKV reference accumulator bound")
    columns = [w[j::2304] for j in range(2304)]
    projection = [[sum(hv*wv for hv,wv in zip(row,column)) + bias[j]*4096
                   for j,column in enumerate(columns)] for row in hidden]
    scores = [0] * (H * L * L)
    for h in range(H):
        for i in range(L):
            query = projection[i][h*64:(h+1)*64]
            for j in range(L):
                key = projection[j][768+h*64:768+(h+1)*64]
                value = sum(q*k for q,k in zip(query,key))
                if abs(value) > (1 << 63)-1: raise ValueError("score accumulator bound")
                scores[(h*L+i)*L+j] = value
    if a.scores:
        recorded = read(a.scores)
        if len(recorded) != H*T*T: raise ValueError("recorded score shape")
        for h in range(H):
            for i in range(L):
                for j in range(L):
                    if scores[(h*L+i)*L+j] != recorded[(h*T+i)*T+j]:
                        raise ValueError("score differs from captured reference")
    table = read(a.table)
    if len(table) != (16 << F) + 1:
        raise ValueError("table shape")
    step, cutoff, one = 1 << (51 - F), -(16 << F), 1 << 20
    compact = [0] * (H*L*L)
    padded = [0] * (H*T*T)
    cs = []
    for h in range(H):
        for i in range(L):
            xs = scores[(h*L+i)*L:(h*L+i)*L+i+1]
            maximum = max(xs)
            def value(xval, c):
                k = rne(xval - c, 51 - F)
                if k > 0:
                    raise ValueError("positive index")
                return 0 if k < cutoff else int(table[k - cutoff])
            def total(offset):
                return sum(value(v, maximum + offset * step) for v in xs)
            lo, hi = 0, 16 << F
            if total(hi) > one:
                raise ValueError("search upper")
            while lo < hi:
                mid = (lo + hi) // 2
                if total(mid) <= one:
                    hi = mid
                else:
                    lo = mid + 1
            c = maximum + lo * step
            if one - total(lo) > (1 << (21 - F)) + T:
                raise ValueError("row tolerance")
            cs.append(c)
            for j, v in enumerate(xs):
                prob = value(v,c)
                compact[(h*L+i)*L+j] = prob
                padded[(h*T+i)*T+j] = prob
    a.out.mkdir(parents=True, exist_ok=True)
    for name, data in [("reference60-ln.i64le", (v for row in hidden for v in row)), ("reference60-qkv.i64le", (v for row in projection for v in row)),
                       ("reference60-score.i64le", scores), ("reference60.i64le", compact),
                       ("reference60-padded.i64le", padded), ("reference60-c.i64le", cs)]:
        write(a.out / name, data)
    names = ["reference60-ln.i64le", "reference60-qkv.i64le", "reference60-score.i64le",
             "reference60.i64le", "reference60-padded.i64le", "reference60-c.i64le"]
    result = {"inputs": HASHES, "ln_fixture_sha256": LN_SHA, "table_sha256": TABLE_SHA,
              "score_crosscheck_sha256": SCORE_SHA if a.scores else None,
              "length": L, "capacity": T, "heads": H, "valid": H*L*(L+1)//2,
              "future": H*(L*L-L*(L+1)//2), "padding": H*(T*T-L*L),
              "outputs": {name: digest(a.out / name) for name in names}}
    (a.out / "reference60.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()

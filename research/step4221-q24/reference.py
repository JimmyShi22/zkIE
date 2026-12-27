#!/usr/bin/env python3
"""Independent Q24 reference from the frozen Step 4.2.2 captured arrays."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def stats(a):
    a = np.abs(np.asarray(a, dtype=np.float64))
    return {"max": float(a.max()), "mean": float(a.mean()),
            "p99": float(np.quantile(a, .99)), "p999": float(np.quantile(a, .999))}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split in ("calibration", "validation"):
        src = args.baseline / (split + "-q12.npz")
        with np.load(src) as f:
            h, w, b, native, baseline = (f[k] for k in ("H", "W", "B", "native_Y", "Y"))
        acc = h @ w
        out = acc + b * np.int64(4096)
        raw = args.out / (split + "-Y24.i64le")
        np.asarray(out, dtype="<i8").tofile(raw)
        decoded = out.astype(np.float64) / (1 << 24)
        decoded12 = baseline.astype(np.float64) / (1 << 12)
        summary[split] = {
            "source_sha256": digest(src), "output_sha256": digest(raw),
            "acc_min": int(acc.min()), "acc_max": int(acc.max()),
            "bias24_min": int((b * 4096).min()), "bias24_max": int((b * 4096).max()),
            "output_min": int(out.min()), "output_max": int(out.max()),
            "q24_vs_native": stats(decoded-native.astype(np.float64)),
            "q12_vs_native": stats(decoded12-native.astype(np.float64)),
            "q24_vs_q12": stats(decoded-decoded12),
            "elements": int(out.size),
        }
        if np.any(decoded-decoded12 < 0) or np.any(decoded-decoded12 >= 1/4096):
            raise ValueError("Q12 floor consistency")
    (args.out/"comparison.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()

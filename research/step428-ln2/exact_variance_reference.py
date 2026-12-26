"""C candidate: arbitrary-precision offline reference, not a proof.

The exact variance is around the unrounded mean. X/A are Q51, D is Q39,
Z and affine weights are Q12. All divisions of signed integers use floor.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
for name in ("residual", "gamma", "beta", "baseline-a", "baseline-b", "baseline-b-aux", "out"):
    ap.add_argument("--" + name, required=True, type=Path)
args = ap.parse_args()
N = 768
BASE = 1 << 20
DMAX = (3 << 44) - 1
CENTER = ((1 << 64) - (1 << 32)) // 2
EPS_DEN = 100000
EPS_NUM = 1

def read(path):
    return np.fromfile(path, dtype="<i8")

def stats(x):
    x = np.abs(x).ravel()
    return {"max": float(x.max()), "mean": float(x.mean()),
            "p99": float(np.quantile(x, 0.99)), "p999": float(np.quantile(x, 0.999))}

def check_relation(row, a, ra, d, z, r):
    if d <= 0 or not 0 <= ra < N or sum(row) != N*a + ra:
        return False
    if len(z) != N or len(r) != N or any(not 0 <= v < d for v in r):
        return False
    if any(x-a != q*d + rem for x, q, rem in zip(row, z, r)):
        return False
    s = sum((x-a)**2 for x in row)
    num = EPS_DEN*(N*s-ra*ra) + N*N*EPS_NUM*(1 << 102)
    den = EPS_DEN*N*N*(1 << 24)
    return d*d*den <= num < (d+1)*(d+1)*den

def calculate(row, gamma, beta):
    a, ra = divmod(sum(row), N)
    v = [x - a for x in row]
    s = sum(x*x for x in v)
    # N*s - ra² = N*sum(x - true_mean)².  No field arithmetic here.
    num = EPS_DEN * (N*s - ra*ra) + N*N*EPS_NUM*(1 << 102)
    den = EPS_DEN*N*N*(1 << 24)
    if num <= 0:
        raise ValueError("nonpositive variance")
    d = math.isqrt(num // den)
    if not (1 << 30) <= d <= DMAX:
        raise ValueError("divisor outside candidate range")
    assert d*d*den <= num < (d+1)*(d+1)*den
    z = [x // d for x in v]
    r = [x - q*d for x, q in zip(v, z)]
    assert all(0 <= x < d for x in r)
    assert d*sum(z) + sum(r) == ra
    assert check_relation(row, a, ra, d, z, r)
    assert not check_relation(row, a+1, ra, d, z, r)
    assert not check_relation(row, a, ra, d-1, z, r)
    broken_r = r.copy()
    broken_r[0] += d
    assert not check_relation(row, a, ra, d, z, broken_r)
    broken_z = z.copy()
    broken_z[0] += 1
    assert not check_relation(row, a, ra, d, broken_z, r)
    lo = [x % BASE for x in r]
    hi = [x // BASE for x in r]
    ll = sum(x*x for x in lo)
    lh = sum(x*y for x, y in zip(lo, hi))
    hh = sum(x*x for x in hi)
    zrlo = sum(q*x for q, x in zip(z, lo))
    zrhi = sum(q*x for q, x in zip(z, hi))
    zz = sum(q*q for q in z)
    rsq = ll + (2*BASE)*lh + BASE*BASE*hh
    reconstructed = d*d*zz + 2*d*(zrlo + BASE*zrhi) + rsq
    assert reconstructed == s
    assert all(-CENTER < v < CENTER for v in (ll, lh, hh, zrlo, zrhi, zz))
    # Negative controls verify the integer reference predicate, not a proof.
    assert not ((d-1)*(d-1)*den <= num < d*d*den)
    assert not ((d+1)*(d+1)*den <= num < (d+2)*(d+2)*den)
    y = [(q*int(g)) // 4096 + int(b) for q, g, b in zip(z, gamma, beta)]
    return y, (a, ra, d, ll, lh, hh, zrlo, zrhi, zz, num.bit_length(), den.bit_length())

x = read(args.residual).reshape(64, N)
g = read(args.gamma)
b = read(args.beta)
a = read(args.baseline_a).reshape(64, N)
b_out = read(args.baseline_b).reshape(64, N)
b_aux = read(args.baseline_b_aux).reshape(64, 3)
if len(g) != N or len(b) != N:
    raise ValueError("weight shape")
out = np.zeros((64, N), dtype="<i8")
rows = []
for i in range(60):
    result, aux = calculate(list(map(int, x[i])), g, b)
    out[i] = result
    rows.append(aux)
args.out.mkdir(parents=True, exist_ok=True)
out.tofile(args.out / "c-output-q12.i64le")
hmax = (DMAX - 1) // BASE
bounds = {
    "sum_r_lo_squared": N*(BASE-1)**2,
    "sum_r_lo_r_hi": N*(BASE-1)*hmax,
    "sum_r_hi_squared": N*hmax*hmax,
    "abs_sum_z_r_lo": N*(1 << 17)*(BASE-1),
    "abs_sum_z_r_hi": N*(1 << 17)*hmax,
    "sum_z_squared": N*(1 << 34),
}
assert all(v < CENTER for v in bounds.values())
obj = {
    "status": "offline exact-integer reference; no proof or model integration",
    "rows": 60, "padded_rows": 4,
    "epsilon": "1/100000", "low_limb_bits": 20, "max_high_limb": hmax,
    "per_row_aggregate_upper_bounds": bounds, "centered_field_limit": CENTER,
    "divisor_changed_rows_vs_B": sum(int(r[2] != int(b_aux[i, 1])) for i, r in enumerate(rows)),
    "max_divisor_abs_difference_vs_B": max(abs(r[2] - int(b_aux[i, 1])) for i, r in enumerate(rows)),
    "actual_D_min": min(r[2] for r in rows), "actual_D_max": max(r[2] for r in rows),
    "actual_max_numerator_bits": max(r[-2] for r in rows),
    "actual_max_denominator_bits": max(r[-1] for r in rows),
    "output_sha256": hashlib.sha256(out.tobytes()).hexdigest(),
    "changed_output_elements_vs_A": int(np.count_nonzero(out[:60] != a[:60])),
    "changed_output_elements_vs_B": int(np.count_nonzero(out[:60] != b_out[:60])),
    "output_abs_difference_vs_A": stats((out[:60].astype(np.float64)-a[:60])/4096),
    "output_abs_difference_vs_B": stats((out[:60].astype(np.float64)-b_out[:60])/4096),
}
(args.out / "c-numeric-results.json").write_text(json.dumps(obj, indent=2) + "\n")
print(json.dumps(obj, indent=2))

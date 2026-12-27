"""D candidate: exact-bigint offline reference and capacity estimates only.

No proof or model integration is implied. Input and mean Q51, reciprocal Qf,
normalized value Q12, affine weights Q12. Negative integer division is floor.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
for name in ("residual", "gamma", "beta", "baseline-a", "baseline-b", "capture", "out"):
    ap.add_argument("--" + name, type=Path, required=True)
args = ap.parse_args()
N = 768
FRACTIONS = (7, 12, 16, 19)
CENTER = ((1 << 64) - (1 << 32)) // 2
SPLIT = 32
EPS_DEN = 100000
EPS_NUM = 1

def read(p):
    return np.fromfile(p, dtype="<i8")

def stats(values):
    values = np.abs(values).ravel()
    return {"max": float(values.max()), "mean": float(values.mean()),
            "p99": float(np.quantile(values, .99)), "p999": float(np.quantile(values, .999))}

def valid_relation(v, recip, fraction, z, remainder):
    modulus = 1 << (39 + fraction)
    return recip > 0 and 0 <= remainder < modulus and v * recip == modulus*z + remainder

def row_info(row, fraction, gamma, beta):
    a, mean_rem = divmod(sum(row), N)
    v = [x-a for x in row]
    sumsq = sum(x*x for x in v)
    # D_real² = (variance + epsilon) * 2^102, including mean rounding.
    variance_numerator = EPS_DEN * (N*sumsq - mean_rem*mean_rem) + N*N*EPS_NUM*(1 << 102)
    scaled_target = (1 << (2*fraction)) * EPS_DEN * N*N * (1 << 102)
    recip = math.isqrt(scaled_target // variance_numerator)
    if recip <= 0:
        raise ValueError("nonpositive reciprocal")
    assert recip*recip*variance_numerator <= scaled_target < (recip+1)*(recip+1)*variance_numerator
    z = []
    r = []
    max_lb = 0
    max_hbc = 0
    for x in v:
        h, low = divmod(x, 1 << SPLIT)
        carry, r_low = divmod(low*recip, 1 << SPLIT)
        w = h*recip + carry
        q, r_high = divmod(w, 1 << (7+fraction))
        rem = (r_high << SPLIT) + r_low
        assert valid_relation(x, recip, fraction, q, rem)
        assert not valid_relation(x, recip, fraction, q+1, rem)
        assert not valid_relation(x, recip, fraction, q, rem+(1 << (39+fraction)))
        assert abs(low*recip) < CENTER and abs(w) < CENTER
        max_lb = max(max_lb, low*recip)
        max_hbc = max(max_hbc, abs(w))
        z.append(q)
        r.append(rem)
    assert recip*sum(v) == (1 << (39+fraction))*sum(z) + sum(r)
    assert recip*recip*sumsq == ((1 << (2*(39+fraction)))*sum(q*q for q in z)
        + 2*(1 << (39+fraction))*sum(q*rem for q, rem in zip(z, r))
        + sum(rem*rem for rem in r))
    y = [(q*int(g))//4096+int(b) for q, g, b in zip(z, gamma, beta)]
    return y, {"reciprocal": recip, "max_abs_z": max(map(abs, z)),
               "max_low_product": max_lb, "max_signed_high_product_plus_carry": max_hbc,
               "max_remainder": max(r)}

x = read(args.residual).reshape(64, N)
g = read(args.gamma)
beta = read(args.beta)
a = read(args.baseline_a).reshape(64, N)
b = read(args.baseline_b).reshape(64, N)
if len(g) != N or len(beta) != N: raise ValueError("affine shape")
capture_sha = hashlib.sha256(args.capture.read_bytes()).hexdigest()
if capture_sha != "d92acb6c0d6a53db8f963ddc676ec33ff3c84354f1d78f1f4e1b1fe8c3cc9ec5":
    raise ValueError("capture hash mismatch")
with np.load(args.capture) as capture:
    native = capture["layer0.ln2.output"][0, :60].astype(np.float64)
args.out.mkdir(parents=True, exist_ok=True)
results = {}
for f in FRACTIONS:
    output = np.zeros((64, N), dtype="<i8")
    rows = []
    for i in range(60):
        output[i], info = row_info(list(map(int, x[i])), f, g, beta)
        rows.append(info)
    output_path = args.out / f"d-q{f}-output.i64le"
    output.tofile(output_path)
    # Under the declared X in [-2^57,2^57), Popoviciu bounds variance
    # by 64². Epsilon >= 1/100000 also bounds the reciprocal above.
    bmax = math.isqrt(EPS_DEN << (2*f))
    bmin = math.isqrt(((1 << (2*f))*EPS_DEN)//(4096*EPS_DEN+1))
    # The separate centered-numerator range alone allows |X-A| < 128
    # real units. This broader condition does not imply |X| < 64.
    bmin_centered_range_only = math.isqrt(((1 << (2*f))*EPS_DEN)//(16384*EPS_DEN+1))
    lmax = (1 << SPLIT)-1
    hmax_abs = 1 << 26
    low_product_max = lmax*bmax
    signed_high_max = hmax_abs*bmax + bmax
    assert bmin > 0 and low_product_max < CENTER and signed_high_max < CENTER
    res_bits = 39+f
    results[str(f)] = {
        "reciprocal_min_sample": min(r["reciprocal"] for r in rows),
        "reciprocal_max_sample": max(r["reciprocal"] for r in rows),
        "reciprocal_min_if_input_in_signed_57_bit_envelope": bmin,
        "reciprocal_min_if_only_centered_value_has_signed_59_bit_envelope": bmin_centered_range_only,
        "reciprocal_max_proven_if_input_bounded": bmax,
        "reciprocal_bound_bits": bmax.bit_length(),
        "remainder_bits": res_bits, "limb_low_bits": SPLIT,
        "limb_high_remainder_bits": 7+f,
        "low_product_worst_bound": low_product_max,
        "signed_high_product_plus_carry_worst_bound": signed_high_max,
        "centered_field_limit": CENTER,
        "max_abs_z_sample": max(r["max_abs_z"] for r in rows),
        "max_low_product_sample": max(r["max_low_product"] for r in rows),
        "max_signed_high_product_plus_carry_sample": max(r["max_signed_high_product_plus_carry"] for r in rows),
        "max_remainder_sample": max(r["max_remainder"] for r in rows),
        "output_sha256": hashlib.sha256(output.tobytes()).hexdigest(),
        "changed_vs_A": int(np.count_nonzero(output[:60] != a[:60])),
        "changed_vs_B": int(np.count_nonzero(output[:60] != b[:60])),
        "output_abs_error_vs_native": stats(output[:60].astype(np.float64)/4096-native),
        "output_abs_difference_vs_A": stats((output[:60].astype(np.float64)-a[:60])/4096),
        "output_abs_difference_vs_B": stats((output[:60].astype(np.float64)-b[:60])/4096),
        "estimated_remainder_bit_planes_before_reuse": res_bits,
    }
# An admissible *range-envelope* example where Q7 returns zero. This does
# not assert that a particular upstream GPT-2 request can realize this row.
edge = [(-(1 << 58) + 2) if i % 2 == 0 else ((1 << 58) - 2) for i in range(N)]
try:
    row_info(edge, 7, g, beta)
    raise AssertionError("Q7 edge should reject zero reciprocal")
except ValueError as e:
    assert str(e) == "nonpositive reciprocal"
_, edge_q19 = row_info(edge, 19, g, beta)
obj = {"status":"offline independent integer reference; no proof and no model integration",
       "valid_tokens":60, "padded_tokens":4, "hidden":N,
       "epsilon":"1/100000", "mean":"Euclidean floor",
       "reciprocal":"floor exact inverse square root with true-mean variance",
       "normalized_output":"Euclidean floor", "capture_sha256":capture_sha,
       "q7_centered_envelope_edge": "zero reciprocal rejected; example is an abstract range-envelope input, not a claim about an actual GPT-2 request",
       "q19_centered_envelope_edge_reciprocal": edge_q19["reciprocal"],
       "range_cost_note":"bit-plane counts are naive remainder widths, not measured proof cost; actual reuse unimplemented",
       "fractions":results}
(args.out / "d-reciprocal-results.json").write_text(json.dumps(obj, indent=2)+"\n")
print(json.dumps(obj, indent=2))

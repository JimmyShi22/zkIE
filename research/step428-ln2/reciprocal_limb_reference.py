"""Check D reciprocal integer carries on saved input; this is not a proof."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np

P = (1 << 64) - (1 << 32)
CENTER = P // 2
RADIX = 1 << 20
N = 768


def digits(x):
    assert x >= 0
    result = []
    while x:
        result.append(x % RADIX)
        x //= RADIX
    return result or [0]


def product(a, b):
    """Return integer product after checking each carry column is in range."""
    aa, bb = digits(a), digits(b)
    carry = 0
    out = []
    peak = 0
    for k in range(len(aa) + len(bb)):
        total = carry + sum(aa[i] * bb[k-i] for i in range(len(aa)) if 0 <= k-i < len(bb))
        assert total < CENTER
        carry, d = divmod(total, RADIX)
        assert d < RADIX and carry < CENTER
        peak = max(peak, total, carry)
        out.append(d)
    assert carry == 0
    value = sum(d * RADIX**i for i, d in enumerate(out))
    assert value == a*b
    return value, peak


def difference(a, b):
    """Check a >= b with explicit unsigned borrow propagation."""
    aa, bb = digits(a), digits(b)
    n = max(len(aa), len(bb))
    borrow = 0
    out = []
    for i in range(n):
        left = aa[i] if i < len(aa) else 0
        right = bb[i] if i < len(bb) else 0
        v = left - right - borrow
        borrow = int(v < 0)
        out.append(v + borrow*RADIX)
        assert 0 <= out[-1] < RADIX
        assert left + borrow*RADIX == right + (1 if i and previous else 0) + out[-1]
        previous = borrow
    if borrow:
        raise ValueError("negative difference")
    result = sum(d * RADIX**i for i, d in enumerate(out))
    assert result == a-b
    return result


def check_row(row, f):
    a, ra = divmod(sum(row), N)
    v = [x-a for x in row]
    s = sum(x*x for x in v)
    w = N*s-ra*ra
    assert w >= 0
    i = 100000*w + N*N*(1 << 102)
    j = 100000*N*N*(1 << (102+2*f))
    b = math.isqrt(j//i)
    if b <= 0:
        raise ValueError("nonpositive reciprocal")
    b2, p1 = product(b, b)
    bp2, p2 = product(b+1, b+1)
    low, p3 = product(b2, i)
    high, p4 = product(bp2, i)
    dlow = difference(j, low)
    dhigh = difference(high, j)
    assert dhigh > 0
    for wrong in (b-1, b+1):
        if wrong > 0:
            assert not (wrong*wrong*i <= j < (wrong+1)*(wrong+1)*i)
    k = 39+f
    pairs = [divmod(x*b, 1 << k) for x in v]
    z, r = zip(*pairs)
    assert b*ra == (1 << k)*sum(z)+sum(r)
    # Reconstruct this signed mean identity column by column.  Each column
    # is checked as an integer below the centered field limit; no full-width
    # value is inserted into a field element.
    bz = b*ra
    zsum = sum(z)
    shift_column, shift_bit = divmod(k, 20)
    columns = max(shift_column+2, (k+19)//20+1, (bz.bit_length()+19)//20+1)
    carry = 0
    max_signed_column = 0
    for col in range(columns):
        limb_sum = sum((v >> (20*col)) & (RADIX-1) for v in r)
        right = (bz >> (20*col)) & (RADIX-1)
        x = carry + limb_sum - right
        if col == shift_column:
            x += zsum*(1 << shift_bit)
        assert abs(x) < CENTER
        max_signed_column = max(max_signed_column, abs(x))
        carry, digit = divmod(x, RADIX)
        assert digit == 0
    assert carry == 0
    assert b*b*s == ((1 << (2*k))*sum(q*q for q in z)
                     + (1 << (k+1))*sum(q*t for q, t in pairs)
                     + sum(t*t for t in r))
    # Build the exact square identity from per-row aggregates of 20-bit
    # remainder limbs. Signed aggregates are split into signed digits before
    # shifting, so even intermediate columns stay below the field center.
    remainder_limbs = [[(v >> (20*a)) & (RADIX-1) for v in r]
                       for a in range((k+19)//20)]
    terms = [(sum(q*q for q in z), 2*k)]
    for a, limb in enumerate(remainder_limbs):
        terms.append((sum(q*v for q, v in zip(z, limb)), k+1+20*a))
        for c, other in enumerate(remainder_limbs):
            terms.append((sum(u*v for u, v in zip(limb, other)), 20*(a+c)))
    coefficients = {}
    for value, shift in terms:
        sign = -1 if value < 0 else 1
        col, bit = divmod(shift, 20)
        for index, d in enumerate(digits(abs(value))):
            coefficients[col+index] = coefficients.get(col+index, 0) + sign*(d << bit)
    lhs = digits(b*b*s)
    columns = max(max(coefficients, default=0)+3, len(lhs)+2)
    carry = 0
    max_variance_column = 0
    for col in range(columns):
        v = carry + coefficients.get(col, 0) - (lhs[col] if col < len(lhs) else 0)
        assert abs(v) < CENTER
        max_variance_column = max(max_variance_column, abs(v))
        carry, digit = divmod(v, RADIX)
        assert digit == 0
    assert carry == 0
    return (max(p1,p2,p3,p4), max(i.bit_length(),j.bit_length(),high.bit_length()),
            dlow, dhigh, max_signed_column, max_variance_column)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--residual", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.residual.read_bytes()
    x = np.frombuffer(raw, dtype="<i8").reshape(64, N)
    result = {}
    for f in (7,12,16,19):
        checks = [check_row(list(map(int, row)), f) for row in x[:60]]
        result[str(f)] = {"rows_checked": len(checks),
                          "max_limb_column": max(t[0] for t in checks),
                          "max_whole_integer_bits": max(t[1] for t in checks),
                          "max_abs_mean_carry_column": max(t[4] for t in checks),
                          "max_abs_variance_carry_column": max(t[5] for t in checks),
                          "minimum_upper_gap": str(min(t[3] for t in checks))}
    report = {"status": "offline integer witness checks; no proof or model acceptance",
              "input_sha256": hashlib.sha256(raw).hexdigest(), "limb_bits": 20,
              "results": result}
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()

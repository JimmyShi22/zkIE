"""Build Q19 variance-column witness fixtures; provenance is not proved."""
import argparse
import math
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--residual", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--remainder-out", type=Path)
p.add_argument("--centered-out", type=Path)
a = p.parse_args()
rows = np.fromfile(a.residual, dtype="<i8").reshape(64, 768)
base = 1 << 20
# Each bounded aggregate uses exactly three signed base-2^20 digits.
shifts = [116] + [59+20*i for i in range(3)] + [20*(i+j) for i in range(3) for j in range(3)]
column_shifts = [[] for _ in range(12)]
for shift in shifts:
    for digit in range(3):
        col, bit = divmod(shift+20*digit, 20)
        column_shifts[col].append(bit)
for col in column_shifts:
    if not col: col.append(0)
tables = [np.zeros((len(c)+3,256), dtype="<i8") for c in column_shifts]
remainders = np.zeros(65536, dtype="<i8")
centered = np.zeros((2,64,256), dtype="<i8")
centered[1,:,:] = 1
for row_index, raw in enumerate(rows[:60]):
    x = list(map(int, raw))
    mean, ra = divmod(sum(x), 768)
    v = [t-mean for t in x]
    s = sum(t*t for t in v)
    i = 100000*(768*s-ra*ra)+768**2*(1<<102)
    j = 100000*768**2*(1<<140)
    b = math.isqrt(j//i)
    qr = [divmod(t*b, 1<<58) for t in v]
    centered[0,row_index,:] = v[:256]
    centered[1,row_index,:] = b
    z = [q for q, _ in qr]
    remainders[row_index*768:(row_index+1)*768] = [r for _,r in qr]
    limbs = [[(r>>(20*k)) & (base-1) for _,r in qr] for k in range(3)]
    terms = [sum(q*q for q in z)]
    terms += [sum(q*r for q,r in zip(z,limb)) for limb in limbs]
    terms += [sum(x*y for x,y in zip(left,right)) for left in limbs for right in limbs]
    buckets = [[] for _ in range(12)]
    for value, shift in zip(terms, shifts):
        sign = -1 if value < 0 else 1
        assert abs(value) < base**3
        for digit in range(3):
            col, bit = divmod(shift+20*digit, 20)
            buckets[col].append(sign*((abs(value)>>(20*digit)) & (base-1)))
    lhs = b*b*s
    carry = 0
    for col, coeff in enumerate(column_shifts):
        entries = buckets[col] or [0]
        digit = (lhs>>(20*col)) & (base-1)
        total = carry + sum(x*(1<<shift) for x,shift in zip(entries,coeff)) - digit
        out, rem = divmod(total,base)
        assert rem == 0 and -(1<<29) <= carry < (1<<29) and -(1<<29) <= out < (1<<29)
        tables[col][:,row_index] = entries + [digit,carry,out]
        carry = out
    assert carry == 0 and lhs < base**12
a.out.mkdir(exist_ok=True,parents=True)
for col, table in enumerate(tables):
    (a.out/f"column-{col:02}.i64le").write_bytes(table.tobytes())
if a.remainder_out: a.remainder_out.write_bytes(remainders.tobytes())
if a.centered_out: a.centered_out.write_bytes(centered.tobytes())
print("12 variance columns; 60 real rows, 196 padded lanes; independent fixtures, not bound claims")

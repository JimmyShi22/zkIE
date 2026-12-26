"""Write Q19 mean-column sample witnesses; not a proof of their origin."""
import argparse
import math
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--residual", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--stats-out", type=Path)
a = p.parse_args()
rows = np.fromfile(a.residual, dtype="<i8").reshape(64, 768)
base = 1 << 20
tables = np.zeros((3, 5, 256), dtype="<i8")
stats = []
for row_index, raw in enumerate(rows[:60]):
    x = list(map(int, raw))
    mean, ra = divmod(sum(x), 768)
    v = [t-mean for t in x]
    s = sum(t*t for t in v)
    i = 100000*(768*s-ra*ra)+768**2*(1<<102)
    j = 100000*768**2*(1<<140)
    b = math.isqrt(j//i)
    qr = [divmod(t*b, 1<<58) for t in v]
    qsum = sum(q for q, _ in qr)
    if a.stats_out:
        limbs = [[(r >> (20*k)) & (base-1) for _, r in qr] for k in range(3)]
        values = [qsum, sum(q*q for q, _ in qr)]
        values += [sum(v) for v in limbs]
        values += [sum(q*v for (q, _), v in zip(qr, limb)) for limb in limbs]
        values += [sum(u*v for u,v in zip(left,right)) for left in limbs for right in limbs]
        stats += values
    b_ra = b*ra
    carry = 0
    for col in range(3):
        rsum = sum((r>>(20*col)) & (base-1) for _, r in qr)
        rhs = (b_ra>>(20*col)) & (base-1)
        total = carry+rsum-rhs+(qsum*(1<<18) if col == 2 else 0)
        out, rem = divmod(total, base)
        assert rem == 0
        tables[col,:,row_index] = [rsum, qsum if col == 2 else 0, rhs, carry, out]
        carry = out
    assert carry == 0
a.out.write_bytes(tables.tobytes())
if a.stats_out:
    a.stats_out.write_bytes(b"".join(v.to_bytes(16, "little", signed=True) for v in stats))
print("three columns; 60 real rows, 196 zero padding rows; inputs unauthenticated")

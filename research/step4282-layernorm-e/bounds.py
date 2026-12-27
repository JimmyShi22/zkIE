#!/usr/bin/env python3
"""Exact rational conservative numerical bounds and a deterministic floor example.

This checks arithmetic of the stated inequalities, not a cryptographic proof or
field-soundness. Inputs are the signed contracts in the D baseline.
"""
from fractions import Fraction as F
from math import isqrt

N = 768
DELTA = F(1, 4096)
EPS = F(1, 100000)
BMAX = F(317)
HALF_FIELD = (18446744069414584321 - 1) // 2

def fixed_bounds(fx, real_abs_bound):
    # sqrt(s^2+eps) <= range/2 + 1/200 for the declared inputs.
    smax = F(real_abs_bound) + F(1, 200)
    assert smax * smax >= F(real_abs_bound)**2 + EPS
    v = BMAX / (1 << fx)
    t = smax * DELTA
    delta_mean = v + DELTA
    tau = 2*t + v*v + 2*DELTA*(1+v) + DELTA*DELTA
    h = delta_mean + DELTA
    rho = tau + 2*DELTA + 2*DELTA*tau + DELTA*DELTA + h*h
    assert 0 <= rho < 1
    error = DELTA + h + 28*rho/(2-rho)
    return delta_mean, tau, error

def near_constant_example():
    x = [1] * (N-1) + [0]
    s = sum(x)
    a, rem = divmod(s, N)
    variance_numerator = N*sum((i-a)**2 for i in x) - rem*rem
    i = 100000*variance_numerator + N*N*(1 << 24)
    j = N*N*100000*(1 << 48)
    b = isqrt(j // i)
    z = [((v-a)*b)//4096 for v in x]
    return a, b, sum(z), N//2

def main():
    for name, fx, m in [("LN1", 12, 8), ("LN2", 51, 64)]:
        dm, tau, e = fixed_bounds(fx, m)
        print(f"{name}: per_element_mean_tolerance={float(dm):.12f} "
              f"mean_sum_bound={float(N*dm):.9f} "
              f"variance_per_element={float(tau):.12f} "
              f"normalized_output_bound={float(e):.9f}")
        print(f"  exact_mean={dm}; exact_variance={tau}; exact_error={e}")
    a,b,s,half=near_constant_example()
    assert a == 0 and b > 0 and s > half
    print(f"LN1 near-constant floor example: A={a}, B={b}, sum_L_integer={s}, "
          f"naive_half_grid_limit={half}")
    max_square = 100000*N*(1 << 17)**2 + N*1295268**2
    assert max_square < HALF_FIELD
    print(f"row_square_max={max_square}; centered_field_limit={HALF_FIELD}")
    print("bounds_arithmetic_ok")

if __name__ == "__main__":
    main()

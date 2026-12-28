"""Exact integer interval checks; no floating-point or sample range premise."""
import json
P = 2**64 - 2**32 + 1
S = 2**60
out = []
for tokens in (16, 64, 512):
    for fraction in (10, 12, 14):
        shift = 51 - fraction
        a, h, k = 2**shift, 2**(shift-1), 12*2**fraction
        lo = -(2**62-1)
        qlo = (lo+h)//a
        ib = k.bit_length()
        tb = max(1, max(-qlo-k, 0).bit_length())
        imax, tmax = 2**ib-1, 2**tb-1
        rhslo = a*(-k-tmax)-h
        rhshi = a*(imax-k)+a-1-h
        assert lo-rhshi > -P and -rhslo < P and imax*tmax < P
        upstream_lo, upstream_hi = -2*S-2**55, 2*S
        # Delta is explicitly nonpositive; the source equation also lifts.
        assert lo-upstream_hi > -P and -upstream_lo < P
        old_num_hi = upstream_lo + 2**62-1
        old_qlo = -(2**(62-shift)-1)
        assert old_num_hi >= 0
        assert (upstream_lo+h)//a >= old_qlo
        assert (0+h)//a == 0
        assert 64*2**56 == 2**62 < (P-1)//2
        out.append(dict(tokens=tokens, exp_fraction_bits=fraction,
                        old_total_bits=62+(62-shift)+shift+62+ib+tb,
                        new_total_bits=62+ib+tb+shift,
                        index_bits=ib, tail_bits=tb, remainder_bits=shift,
                        old_quotient_min=old_qlo,
                        implied_quotient_min=(upstream_lo+h)//a,
                        equation_min=lo-rhshi, equation_max=-rhslo,
                        product_max=imax*tmax,
                        delta_equation_min=lo-upstream_hi,
                        delta_equation_max=-upstream_lo,
                        score_envelope=2**62, retained_score_bound=S))
print(json.dumps(out, indent=2))

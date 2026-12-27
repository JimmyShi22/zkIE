# Conditional numerical bound for a row-shared Softmax offset

This derives a sufficient quality bound, not a proof implementation or a claim that a particular table has already been certified. Let a row have n valid entries (1 ≤ n ≤ 64), scores x_i and one shared real C, and let s_i = exp(x_i)/sum_j exp(x_j). Let p_i be the Q20 output produced by rounding x_i-C to a Qf grid with nearest-even and applying the authenticated EXP table; future masked entries are exactly zero and are excluded from the sum.

Assume every in-range table entry is the nearest-even Q20 rounding of exp at its represented grid point, all out-of-range values are constrained to zero only where the same Q20 rounding is zero, and positive table indices are rejected. The table digest authenticates bytes but alone does not establish these mathematical assumptions. With delta = 2^(-f-1), a = exp(delta)-1 and eta = 2^(-21), each valid element obeys

    |p_i - exp(x_i-C)| ≤ a exp(x_i-C) + eta.

For the [-16,0] table and f in {10,12,14}, the below-table case satisfies exp(-16+delta) < eta, so the same bound applies. This assumes the table's complete contents and tail cutoff have been independently certified with directed bounds.

Let U = sum_i exp(x_i-C) and d = epsilon + n*eta, where the proof enforces |sum_i p_i - 1| ≤ epsilon. Provided d < 1 and a < 1,

    U_min = (1-d)/(1+a) ≤ U ≤ (1+d)/(1-a) = U_max,
    -ln(U_max) ≤ C - log(sum_i exp(x_i)) ≤ -ln(U_min),
    |p_i-s_i| ≤ a*U_max + eta + max(|U_min-1|, |U_max-1|).

Thus the bound covers every satisfying C and output, not just the value selected by inference. Multiple satisfying quantized outputs are permitted; this is different from the preceding unique-grid-selection proof. Additional application-level precision requirements must be compared with this bound before selecting epsilon.

A sufficient candidate inference rule is binary search in steps h=2^(-f) from a row maximum, choosing the first grid offset whose rounded Q20 row sum is at most 1. If the preceding sum is greater than 1, exact table rounding implies the chosen deficit is at most 2*h + 2*n*eta: nearest-even tie parity can make consecutive rounded indices differ by two grid steps. At offset zero the row maximum contributes exactly 1. With n ≤ 64, candidate integer Q20 tolerances are 2112, 576 and 192 for f=10,12,14 respectively. This existence argument is conditional on the table assumptions and is not an implemented constraint or measured result.

Implementation obligations remain: bind the row C vector and its broadcast; prove input-minus-C and nearest-even rounding without field wrap; constrain the fixed causal mask and zero padded rows separately; bind every lookup to the authenticated table; enforce the stated row bound for valid rows; constrain C and all intermediates to a non-wrapping range; freeze f, epsilon and table bounds into the DAG; and check all resulting proof claims. In particular, a prover-side check or a sample-derived error is not a substitute for verifier-enforced constraints.

For a frozen, integer-only budget check, use `a ≤ 1/(2^(f+1)-1)` and n ≤ 64. Writing R=2^20, A=2^(f+1)-1 and E for the configured integer row tolerance, a sufficient per-item absolute bound in Q20 units is

    ceil((2R + (E+32)(A+1))/(A-1) + 1/2).

This bound follows from the upper U endpoint and is conservative. The node configuration must reject any declared probability budget below it; the frozen graph records the budget and the table-certification condition. The bound concerns ideal real Softmax of the integer score inputs, not native FP32 equivalence.

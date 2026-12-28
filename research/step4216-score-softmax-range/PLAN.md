# Score and Softmax range reuse

Baseline: b61088202dd63fa849aacec50d7a8aa44a0e8449. Status: implemented conservative candidate; final Model and regression acceptance passed.

Keep numerical contracts, weights, inputs, rounding, masks and PCS 32/10 unchanged.
Reuse the existing independent T64/T512 model entry point and evidence.

1. Audit architecture and authenticated Score/Softmax intervals.
2. Derive the joint rescale/positive-part relation and its integer lifting bounds.
   Start with existing Range, Affine and Product protocols; preserve explicit
   nonpositive input and nonnegative index obligations unless an equivalent
   authenticated replacement is implemented and tested.
3. Component equivalence, configuration, boundary and rejection tests; compare
   costs against the existing path. No sample-based removal of constraints.
4. Freeze implementation; run Workspace tests, Release/fmt, real L60/T64 and
   L500/T512 Model C/I/P/V plus saved-proof independent replay and exact integer
   comparisons. Record actual coverage and all retained constraints.
5. Directory audit, report, normal fast-forward PR update and resource release.

The Score interval is currently an explicit inclusive +/-2^60 model contract,
not merely a redundant description of signed29 Q/K products. The latter alone
gives a 2^62 envelope. Removing the tighter contract requires an additional
certified implication; until established the existing check remains.

A first conservative composition will retain the input nonpositive range and
index nonnegative range, while removing the materialized quotient and its range,
and relying on authenticated upstream Score/C intervals for the narrower original
numerator interval. This is not yet an implemented or accepted optimization.


## Candidate checkpoint

Generic joint relation implemented and integrated. Core endpoint/configuration
tests and three EXP precision lookup tests passed. Three alternating component
comparisons show a reduction from six to four ranges and 29/38 to 19/25 local
commitments/openings. Complete Model and Workspace acceptance is pending.
Score remains explicitly constrained; no contract enlargement was adopted.

## Final acceptance

Both real buckets and independent saved-proof replay passed on e63feec7515d01304871971f5939e5d332a92fa1.
Workspace: 333/0/53; basic buckets, Release targets and fmt passed.
See REPORT.md for measured results, preserved Score check and unimplemented
endpoint-marker alternative. Final report-only changes preserve the tested
executable source and dependency tree.

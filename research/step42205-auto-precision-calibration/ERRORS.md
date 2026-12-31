# Engineering findings

No numerical run has been discarded or relabelled because a target range fails.
Held-out violations are research outcomes and remain in the complete statistics.

During local boundary review, the initial precision estimate's `log2(M/A)` could
underflow/overflow its intermediate ratio for finite extreme A. It was changed
to `log2(M)-log2(A)` with the same checked power-of-two boundary correction.
Tests cover zero, the smallest positive float, a very large finite float and the
exact signed-boundary neighborhood. All72 frozen estimates are unchanged. This
estimate is descriptive: candidate selection itself exhaustively evaluates
Q24 down toQ12 using actual integer ranges. The frozen configs and numerical
inference were not changed or re-fitted. The full numerical run's exact source
is recorded separately from this local estimator boundary repair and analysis.

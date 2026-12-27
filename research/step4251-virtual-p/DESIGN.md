# Virtual probability claim

The production Block reduces the two evaluations of P: the Attention×V input
claim and a row-sum claim. The row-sum relation opens only its row-sum tensor
and derives a pending P evaluation. The existing generic claim merger binds
both points and values, uses equality polynomials, transcript-derived random
coefficients and a sumcheck, and returns one pending P claim. The pointwise
product relation reduces that claim to openings of the EXP output and the mask.
It never commits or opens P. Its binding includes the request, producer roots,
shape and scoped claim; the merge has a dedicated transcript scope. Mask,
EXP lookup, row normalization and their existing range checks remain in force.

P remains available as inference/proving data; it is not a public terminal in the
Block. The standalone Softmax component test retains a committed P because its
statement directly exposes P. Proof and DAG versions change for the Block. Prior
proofs are not promised compatible. This implementation does not change the
integer model, Q44 output, numeric configuration, or research security settings.

Other possible later investigations include the committed V range tensor and
other internal committed boundaries. Whether a specific boundary is removable
requires checking the associated protocol and all consumers; no further change
is made here.

# LN2 preliminary numeric checkpoint

This is an independent numeric reference, not an end-to-end model proof.
GPT-2 checkpoint revision 607a30d783dfa663caf39e06633721c8d4cfcd7e,
weight digest, native capture digest and result digests are recorded in
`evidence/numeric-results.json`. Gamma and beta are block 0 ln_2 parameters;
epsilon is 1/100000. The previous residual capture is converted by signed
Euclidean floor, with shift 51-12=39 and remainder in [0,2^39).

The inherited 16-bit Q12 LN1 input range is insufficient: 330 of 46,080
valid elements lie outside [-32768,32767], with observed min/max -68592 and
71446. A separate 19-bit Q12 LN2 instance is configured; its range is a
constraint to be proved, not a claim that all admissible previous-stage outputs
fit. The real captured example matches the independent LN2 integer output for
all 46,080 valid elements. T16 and T512 component construction and computation
were checked, not their proofs. T64 component construction and computation
were checked with the original FP32 weights and capture. No complete Block
proof, virtual rescale claim routing, padding proof or final regression has yet
been verified at this checkpoint.

A Q51-to-Q12 signed-floor test checks negative Euclidean division, endpoints,
remainder bounds, a virtual numerator proof and incorrect configuration/remainder
rejection. The floor implementation uses checked bounds and supports the required
39-bit shift; its prior 30-bit limit was a capability limit.

An intermediate component proof links three LN input commitments to three
constant-floor relations, verifies their shared quotient roots, and reduces the
three resulting residual claims to one. It passes a captured 60-token test and
rejects altered request/output and an omitted floor relation. It is not the
complete Block proof: the residual claim is not yet passed into the projection,
the exact graph DataNode identity still needs to be bound, and the existing
LayerNorm input terminal still uses commitments rather than a virtual input.

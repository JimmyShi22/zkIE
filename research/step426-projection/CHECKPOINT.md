# Historical Step 4.2.6 checkpoint — superseded by REPORT.md

The saved input is the previous accepted 60-token Context [12,64,64] in Q44;
the pretrained weight checkpoint is SHA256
`248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`.
Run `capacity.py` with that checkpoint, the saved Context and an output JSON.
The script reads the FP32 `h.0.attn.c_proj` weight and bias directly, uses RNE
for Q12 weights and for the candidate Context rescale and bias, and compares
candidate Q51 and Q56 using exact integer differences. It performs no proof.
The context and checkpoint hashes, all numbers and per-bucket bounds are in
`capacity-results.json`.

Conditionally on P >= 0, per-row P sum <= 2^20 + 192 for T64, signed
28-bit V, and authenticating the exact Q12 weight and bias, each Q44 Context
integer has magnitude <= (2^20+192)*2^27 = 140,763,258,159,104. Bound each
output channel by that number times its static sum of absolute Q12 weights,
plus the absolute aligned bias. Maximum static column sum is 1,494,954; the
resulting Q56 output bound 210,455,419,323,347,369,984 exceeds Goldilocks
centered limit 9,223,372,034,707,292,160. This conservative bound does not
prove that an actual output wraps and does not establish Q56 impossibility.

As an offline candidate, RNE divide the Q44 Context by 32 to Q39 before the
Q12 projection. Its Q51 maximum per-column bound is
6,576,731,853,854,605,312; adding the stated signed-16/Q12 residual bound
still fits. These are conditional mathematical calculations, not constraints
implemented or proved in the current graph. The existing Linear constructor
uses a looser uniform maximum-weight product and rejects this candidate with
`linear field wrap`; passing it requires binding suitable per-column bounds
to the actual static commitments and proving the Context rescale and producer
claims. The fixed-floor protocol currently uses a committed numerator. No
change is made here to bypass either check.

For these 60 rows (46,080 valid outputs), offline Q51 vs Q56 maximum absolute
change is 3.056761788133855e-11 and mean 1.0944843640092584e-12. The maximum
observed Q56 integer magnitude is 1,279,270,488,816,746,496. These observations
are not range guarantees or a comparison with native FP32 inference. No Q51
proof cost, final precision choice or integrated model result is available.

A generic adjacent-axis claim point permutation has a focused MLE test for
T16/T64/T512 and padded heads. It is not yet connected to the GPT-2 Block,
its public output, the linear proof or a complete padding/claim acceptance.
The actual output projection, authenticated real weights, Q44-to-Q39 proof,
full model and workspace acceptance, independent verifier, FP32 error,
benchmarks, and PR update remain unfinished. No change is made to the
previous accepted model or security parameters.

Focused Release tests run on this checkpoint: the tensor-view permutation test
passed for three bucket sizes (1 test), and `linear_static_bound_checkpoint`
passed (1 test), confirming the existing constructor returns
`linear field wrap` for the stated Q51 uniform-bound configuration. These are
not full Model tests. Log SHA256: tensor view
`b388863f47863a6a35370bd5a68d6b9b12399d7a28c1f7079b82bcdb09034d19`;
linear bound `2e77ab3f683447afb615236442f03128510c048c1f58304bf76f2e0565d2cd5f`.

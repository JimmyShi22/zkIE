# Step 4.2.6: head concatenation and output projection

The single `Gpt2Block` entry point now connects the prior Attention×V Context
through a head-layout view and the existing general Linear relation with real
GPT-2 Block 0 `attn.c_proj` weights and bias. The logical Context is not
independently committed or opened; a committed quotient and remainder implement
the required rescaling. The complete numerical bounds, static parameter
binding, padding and claim path are described in [DESIGN.md](DESIGN.md).
Residual Add and LN2 are not implemented.

The executable source tested was commit
`5dcb7f9a8e1633bb58f89fce12bc9bbaa77b7874`, tree
`344ec4f21773c277c541538f98b2b09ffea1bd79`, based on accepted PR head
`fbaea0a406be61b500bbd3d014363253ecde440a`. The later delivery commit only
adds this report, evidence summaries and documentation. The tested worktree
was clean. The [reproduction script](reproduce.sh) and
[artifact hashes](evidence/artifacts.sha256) identify inputs, generated
reference data, saved proof, publication and full logs; large artifacts remain
in the authorized test-machine evidence directory.

## Integer range and precision

The previous Context is Q44. Q56 projection with Q12 weights has a conditional
worst-case bound 210,455,419,323,347,369,984, above the Goldilocks centered
limit 9,223,372,034,707,292,160, when derived from the already-proved P row
sum, V signed range, and exact static per-column weights. This fails to certify
Q56 with these bounds; it is not a claim of Q56 impossibility or an observed
wrap. Q52 also exceeds the bound. The implemented candidate applies a proved
five-bit Euclidean floor to Q39, then Q12 weights and Q51 bias yield Q51. Its
maximum T64 bound is 6,576,731,853,854,605,312; the conditional future
residual bound is 6,594,746,252,364,087,296. The latter assumes the existing
signed-16/Q12 input contract and is only an analysis: no residual is proved.
Each valid multiplication, absolute sum, bias and integer output is covered by
the bounds in the design. The actual roots and parameter digests are bound to
the approved graph; the verifier authenticates the static values. A single
field Q51 is the highest whole-bit rescale supported by these stated bounds;
stronger authenticated bounds or limbs are not ruled out.

The output precision, floor range widths and quality budget are explicit
`ModelParameters.output_precision` instance data. The currently supported
numeric setting is `output_projection_q51()`; unsupported numeric settings
return an error. The quality budget is separately bound and tested. The Q56
candidate has no proof-cost measurement because it was not implemented with a
certified field representation. [Capacity data](capacity-results.json) are
conditional calculations and separately labelled observations.

## Same-machine results

Both columns are one Release run on the same hardware and input, real GPT-2
124M Block 0, L60/T64, 12 heads, Q51 scores, Q14 EXP, Q20 probability, Q24 V,
Q44 Context, 16 PCS threads and 32-bit research security / 10-bit PoW. The
baseline ends at Attention×V; the new run includes output projection. Peak RSS
and process CPU include each complete test process and its negative controls.
Single runs do not establish a timing distribution.

| Metric | Baseline | With output projection |
|---|---:|---:|
| Commit | 0.369927 s | 0.480402 s |
| Inference | 0.237151 s | 0.315799 s |
| Prove | 20.439560 s | 22.241274 s |
| Verify | 0.584966 s | 0.710682 s |
| Prover PCS commitments / openings | 239 / 382 | 249 / 400 |
| Merge proofs / product sumchecks | 226 / 400 | 232 / 413 |
| Proof size | 8,695,256 B | 9,201,547 B |
| Peak process RSS | 554,092 KiB | 678,132 KiB |
| Process CPU | 637.22% | 675.35% |

Output-projection inference, proving and verification were respectively
0.090461 s, 2.080663 s and 0.123207 s. Its Prove scope made 10 PCS
commitments and 18 openings. The whole Prove delta is 1.801714 s; node timings
and protocol timings overlap and must not be summed. Within projection, the
range Prove scope was 1.155340 s inclusive. Verifier initialization took
0.160820 s and includes two static commitment computations; Verify timing is
separate. The prior and current process-level RSS include different negative
controls, so the RSS difference is not attributed solely to this operator.

| Prove scope, exclusive of named children | Commitments | Openings |
|---|---:|---:|
| LayerNorm | 126 | 222 |
| QKV excluding LayerNorm | 0 | 6 |
| Score excluding QKV | 6 | 6 |
| Softmax | 104 | 145 |
| Attention×V excluding upstream | 3 | 3 |
| Output projection, rescale and view openings | 10 | 18 |
| Total | 249 | 400 |

The [scoped measurement CSV](evidence/pcs-classification.csv) contains all
459 actual phase/scope/event entries. PCS calls occur once at their deepest
scope; timers are inclusive. In Commit, 15 static commitments were made. The
fresh verifier authenticates projection weights and bias with two commitments;
Verify made one projection output commitment and checked 18 projection
openings. The logical Q44 Context and concat view have no separate PCS
commitment/opening; the current floor quotient is a committed protocol witness.

## Accuracy and tests

For the 60 real captured rows, comparing to the same-forward original FP32
capture: the end-to-end output maximum/mean absolute errors are
0.0206284444 / 0.0006732425 (P99 0.0048602878, P99.9 0.0114325125). With
the same Q44 Context and original weights evaluated in offline float64,
projection quantization adds max/mean 0.0013156046 / 0.0002439769. The
float64 projection of the Q44 Context versus native FP32 output differs by
max/mean 0.0205831334 / 0.0005658642; this includes upstream differences and
FP32 arithmetic, so it is not a pure upstream isolation. The separate Q51
floor vs unrounded Q56 calculation using the same Q12 weights has observed
max/mean error 6.0701610e-11 / 2.1584608e-12. These are observations, not
worst-case guarantees. Full percentiles and source hashes are in
[evidence/reference.json](evidence/reference.json).

- Format, default-model library check and Debug Workspace test-target build
  passed. Release Workspace ordinary tests: 93 groups, 269 passed, 0 failed,
  40 ignored. Ignored tests were not treated as passed.
- The user-facing 60-token `Gpt2Block` completed Commit → Inference → Prove →
  Verify. All 49,152 returned integers, including four zero padding rows,
  matched an independent integer reference. A separate process loaded and
  verified the saved proof and publication.
- Negative tests rejected wrong request/bucket/publication, output and padding,
  C, mask, EXP, score and range claims, lookup index, normalization, omitted
  projection, wrong floor, omitted view or linear proof, changed precision,
  changed projection weights/bias, omitted Attention×V and its value range,
  and incorrect or missing prior claim reductions. Generic blocked-view tests
  cover axes, padding, wrong claims and wrong request binding; the supported
  quality-budget change produces a different DAG and cross-configuration
  verification is rejected.
- T16/L16 and T512/L65 each built only the selected graph, committed and ran
  integer inference, matching the T64 reference on the first 16 and 60 real
  rows respectively and checking padded zeros. Neither is a full proof; the
  T512 input includes five zero rows after the 60 captured rows.
- DAG ID changed from
  `1e7509c1e7471a342b50ae08aedce21d84312a06794e9b404cb79b9dfa8d3079` to
  `b0de0f04fee8b0f9d900232507ebff49e0e872680e7de95cb693e68563225c71`.
  Publication and proof encodings were versioned. Cross-version proof
  verification was not run and compatibility is not claimed.
- These checks establish the stated integer graph under the research security
  configuration, not FP32 bit-exactness, production security, a 512-token
  full proof, or the correctness of a later residual/LN2.

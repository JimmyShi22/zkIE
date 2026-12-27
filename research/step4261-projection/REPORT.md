# Step 4.2.6.1: Output projection claims and precision

The chosen candidate remains Q44 Context → floor by 32 → Q39 × Q12
weights → Q51. With the same 60 real tokens and captured GPT-2 Block 0
weights, Q44 × Q7 is faster in the measured run, but its additional weight
quantization error is much larger. This is a sample-based choice, not a
universal quality guarantee.

The tested executable source is commit
`d09f08549740793e39dae239c6c776828fc2b62e`, tree
`45ebc066a2ac4b62f88e717300562a6712fd1266`. Its worktree was clean when
the run began. Later commits add an explicit wrong-mapping negative test and documentation;
production source, dependencies, and fixtures are unchanged. The
[reproduction script](reproduce.sh), [data](evidence/reference.json),
[all scoped PCS counts for A](evidence/pcs-a.csv) and
[for B](evidence/pcs-b.csv), and
[artifact hashes](evidence/artifacts.sha256) accompany this report. Full logs,
saved publications, inputs and proofs are retained in the authorized test
environment; their hashes are in the manifest. The manifest paths are relative
to the evidence directory.

## Implementation and constraints

The general Linear direct-claim relation authenticates the static W and bias
and reduces the public output evaluation directly to X and W. Its output and
accumulator have no PCS commitment or opening; the public output is evaluated
on its own padded T×1024 domain, rather than being extended to the 2^20
weight domain. Static W uses the natural padded 1024×1024 domain and bias its
native padded 1024 domain. A future consumer can supply a virtual claim.

The head concat is an axis/view mapping. Compute reads that view without
materializing an additional row-major integer tensor. The proof still
constructs temporary field-element chunks for its existing matrix protocol.
The Q44 Context is not independently committed. The Q39 quotient is virtual:
its 44-bit virtual-input range claim is merged with Linear's three view claims,
then reduced through X = 32Q + R. R remains committed and range-checked to
five bits. No quotient range constraint is dropped. See [DESIGN.md](DESIGN.md)
for the field/integer-lift condition and negative-floor semantics. In B there
is no dynamic rescale or floor witness.

Model identity and DAG bind each instance's precision, static roots and
relation version. The change uses proof format v10 and new DAG identities;
old v9 projection proofs are not format-compatible. The static W and bias
prover data are reused. A fresh verifier still reauthenticates their two
commitments during initialization; that cost is reported separately.

## Capacity

For T64, the already-proved nonnegative Q20 P, row-sum tolerance 192, and
signed 28-bit Q24 V give |Context_int| ≤ 140,763,258,159,104. The column
bounds use the actual authenticated quantized W and bias, not observed model
outputs. The Goldilocks centered limit is 9,223,372,034,707,292,160.

| Bound | A: Q39 × Q12 | B: Q44 × Q7 |
|---|---:|---:|
| Input absolute bound | 4,398,851,817,472 | 140,763,258,159,104 |
| Maximum absolute weight integer | 13,587 | 425 |
| Maximum product absolute bound | 59,767,199,643,992,064 | 59,824,384,717,619,200 |
| Max column weight L1 | 1,494,954 | 46,709 |
| Max column |X|·Σ|W|+|bias| | 6,576,731,853,854,605,312 | 6,575,561,759,271,157,760 |
| Plus conditional Q51 residual bound 2^54 | 6,594,746,252,364,087,296 | 6,593,576,157,780,639,744 |

The column L1 bound also covers every partial sum; the bias is included.
The final row is only a pre-assessment assuming the prior signed-16/Q12 input
contract. No residual relation or proof is implemented. Bounds use the
configured Q14 T64 tolerance and must be recomputed for other configurations.

## Same-machine Release measurements

Real GPT-2 124M Block 0, 60 tokens/T64, 12 heads, Q51 score, Q14 EXP,
Q20 P, Q24 V, 16 PCS threads, research security 32 bits / PoW 10 bits. Each
column is a single run, so the measurements do not characterize noise.
The baseline is f0b4519b with the same machine and configuration. RSS and CPU
cover the whole test process including negative checks.

| Metric | Baseline | A Q39×Q12 | B Q44×Q7 |
|---|---:|---:|---:|
| Commit | 0.480402 s | 0.480566 s | 0.481125 s |
| Inference | 0.315799 s | 0.343011 s | 0.320985 s |
| Prove | 22.241274 s | 21.602439 s | 20.630955 s |
| Verify | 0.710682 s | 0.605559 s | 0.590861 s |
| Projection inference | 0.090461 s | 0.116281 s | 0.093812 s |
| Projection Prove | 2.080663 s | 1.427262 s | 0.264414 s |
| Projection Verify | 0.123207 s | 0.018204 s | 0.002888 s |
| Projection Prove C/O | 10 / 18 | 7 / 10 | 0 / 2 |
| Full Prove C/O | 249 / 400 | 246 / 392 | 239 / 384 |
| Full Range Prove calls | not recorded here | 64 | 62 |
| Full Merge / product Sumcheck | 232 / 413 | 233 / 414 | 227 / 402 |
| Projection Range Prove inclusive | 1.155340 s | 1.147990 s | 0 |
| Proof bytes | 9,201,547 | 8,980,292 | 8,739,619 |
| Peak process RSS | 678,132 KiB | 703,168 KiB | 672,380 KiB |
| Process CPU | 675.35% | 636.77% | 635.01% |
| Verifier initialization | 0.160820 s | 0.160925 s | 0.166145 s |

The A inference increase is an observation from single runs, not an
attributed or statistically established regression. Timings overlap; do not
sum nested protocol times. Projection A's 7/10 consists of the remainder and
range witnesses plus static W/bias openings; B's 0/2 is the static W/bias
openings. Neither has a separate Context, Concat, quotient, accumulator, or
output opening. The two static projection commitments are created during
Commit and rechecked when a fresh verifier is initialized.

| Exclusive Prove scope | A C/O | B C/O |
|---|---:|---:|
| LayerNorm | 126 / 222 | 126 / 222 |
| QKV excluding LayerNorm | 0 / 6 | 0 / 6 |
| Score excluding QKV | 6 / 6 | 6 / 6 |
| Softmax | 104 / 145 | 104 / 145 |
| Attention×V excluding upstream | 3 / 3 | 3 / 3 |
| Output projection including range | 7 / 10 | 0 / 2 |
| Total | 246 / 392 | 239 / 384 |

Classification records actual deepest scope per PCS call; protocol times are
inclusive. Full CSVs retain the detailed calls and reconcile all phases.

## Numerical comparison

46,080 valid elements; absolute error max / mean / P99 / P99.9. The upstream
projection comparison is the offline float64 result on the same Q44 Context
and original weights versus same-forward native FP32 output; it includes
upstream differences and floating-point arithmetic, not a pure isolated
upstream error.

| Reference comparison | Max | Mean | P99 | P99.9 |
|---|---:|---:|---:|---:|
| Same Context/original W versus native output | 0.0205831 | 0.000565864 | 0.00482457 | 0.0115662 |
| A weight quantization, same Context | 0.00131560 | 0.000243977 | 0.000786041 | 0.00102155 |
| A floor only, same quantized W | 6.07e-11 | 2.16e-12 | 1.71e-11 | 3.76e-11 |
| A total added versus same Context/original W | 0.00131560 | 0.000243977 | 0.000786041 | 0.00102155 |
| A versus native FP32 output | 0.0206284 | 0.000673243 | 0.00486029 | 0.0114325 |
| B weight quantization, same Context | 0.0491222 | 0.00791975 | 0.0260919 | 0.0346329 |
| B versus native FP32 output | 0.0494140 | 0.00797611 | 0.0263689 | 0.0350179 |

B does not rescale; its approximately 1e-14 difference between two floating
evaluation paths in the JSON is numerical comparison noise, not rescaling.
No float32 bit-exactness is claimed. The configured quality metadata is
frozen in each DAG; these empirical FP32 comparisons are not a deterministic
proof of a worst-case quality budget.

## Validation and limits

- Workspace Release ordinary tests: 93 groups, 270 passed, 0 failed,
  40 explicitly ignored. Debug workspace test targets and the default
  production library build passed; fmt passed.
- Both A and B ran the actual Gpt2Block Commit → Inference → Prove → Verify.
  Each matched an independently computed integer reference on all 49,152
  outputs, including zero padding. Each saved proof and publication passed
  verification in a fresh process.
- Model negative checks reject wrong request/bucket, output/padding, weights,
  bias, precision, C, mask, EXP, score/range/lookup claims, missing
  normalization, projection, Linear and upstream relations, and changed or
  omitted claim reductions. A also rejects a changed floor remainder.
  B has no floor relation. A/B cross-configuration verifier construction is
  rejected. The blocked-view test checks all three bucket sizes, correct
  head mapping, a different legal head mapping, and out-of-range mapping.
  A separate claim-merge test verifies rejection of the different legal head
  mapping against a proof built for the correct mapping.
- Both configurations built/committed and ran T16/L16 and T512/L65 inference.
  The T512 input has five zero rows after the 60 captured tokens; no T512
  complete proof or 512-real-token performance is claimed.
- No Residual Add or LN2 is implemented. FP32 fidelity is only the recorded
  real-data sample. Security parameters and integer range constraints were not
  reduced.

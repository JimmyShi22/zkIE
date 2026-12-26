# Step 4.2.8: A/B/D comparison and reciprocal Tensor LayerNorm

The model's default remains A. B and D are explicitly selected experimental
configurations; C is retained only as an offline reference. The complete
executable source tested here is commit `714661cbb70e43496edd3ee080188eed750ce95b`,
tree `cf8499a88c6cd7598554dbea399c265a805ae515`. The documentation-only delivery
commit can have a different tree; it does not change executable sources.
Real GPT-2 124M block 0 weights and captured input are used: 60 valid tokens,
T64, 12 heads, Q15 probabilities, Q51 residual, 16 PCS threads and serial
other computation, Release, research security 32/10. The input/weight hashes
and prior reference provenance remain in the existing numeric report.

| Configuration | Commit s | Inference s | Prove s | Verify s | Prove C/O | Proof bytes | Peak RSS KiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0.487019 | 0.380063 | 27.259567 | 1.086399 | 405/655 | 14,428,220 | 822,032 |
| B | 0.487876 | 0.376093 | 33.462903 | 1.299051 | 571/887 | 20,031,800 | 864,252 |
| D | 0.504086 | 0.467286 | 33.642151 | 2.408670 | 1612/2824 | 23,933,173 | 982,992 |

The A and B paths retain their original LN1; D explicitly selects the same
reciprocal Tensor LayerNorm implementation for both LN1 and LN2. Consequently
D is a whole-model semantic change, not a measurement of only replacing LN2.
D's old-versus-new LN1 offline comparison changed 384 of 46,080 valid values:
maximum 1/4096 and mean absolute difference 0.0000020345. D is not bit-exact
with A. A remains recommended as the default for this experiment: D was slower,
uses more commitments and openings, and its sample FP32 mean error is larger.
No result here is a blanket numerical-quality guarantee.

D relation scopes, seconds (inclusive; overlapping protocol counts and times
must not be added to the parent node time):

| Relation | LN1 prove | LN1 verify | LN2 prove | LN2 verify |
|---|---:|---:|---:|---:|
| source ranges | 2.082867 | 0.336541 | 5.053844 | 0.701263 |
| row | 0.846035 | 0.108283 | 1.414186 | 0.271920 |
| statistics | 0.282312 | 0.036265 | 0.974312 | 0.125175 |
| mean | 0.199959 | 0.025019 | 0.417272 | 0.048202 |
| product | 0.712539 | 0.052080 | 4.973044 | 0.286802 |
| affine | 0.703235 | 0.047655 | 0.684373 | 0.046871 |

D's full-model Prove recorded 443 range proofs. Instrumented LN1 relation
scopes account for 150 range proofs, 384 PCS commitments and 910 openings;
the enclosing LN1 timing records 517 commitments including setup. LN2
relation scopes account for 267 range proofs, 753 commitments and 1,756
openings; setup outside that scope is not included. These nested attributions
are not standalone proof counts and must not be added to enclosing counters.
Limb and carry work is included in row, statistics and product scopes; there
is no separate exclusive limb/carry timer. Its source inputs,
normalized values, remainders, limbs and row statistics are committed and
shared across subrelations; this implementation does **not** yet reuse the
original range bit tensors for all limbs or make those intermediate sources
virtual. The additional PCS cost is real, not an optimized virtual-claim
result. Its reported CPU utilization and RSS cover the whole benchmark process,
including checks around the measured proof. A/B/D separate proofs have different
DAG identities and proof encodings. Saved A and B proofs were independently
accepted by the verifier built from the tested source, and each newly generated
A/B publication identity matches its respective saved identity. This is not
cross-config proof acceptance. D's frozen range configuration changed its
identity relative to the previous D checkpoint.

## Integer design and experiment boundaries

For each row the reciprocal implementation uses Euclidean floor. If
`sum(X)=N*A+RA`, `0<=RA<N`, and `S=sum((X-A)^2)`, then
`I=den*(N*S-RA^2)+N^2*eps_num*2^(2*F_X)` and
`J=den*N^2*2^(2*(F_X+F_B))`. Positive B is selected using the adjacent-square
inequalities `B^2*I <= J < (B+1)^2*I`; `Z=floor((X-A)*B/2^k)` with
`k=F_X+F_B-F_Z` and bounded Euclidean remainder. For fixed admissible X and
configuration, this specification selects one B and Z; it is an integer
specification, not bit-exact FP32 LayerNorm. The real epsilon 1/100000 and the
mean remainder correction are included. Large terms use bounded limbs and
carries instead of a single field element. Frozen instance configuration and
its range checks determine the direct Q12 path or split Q51 path; unsupported
configurations reject. The Gamma/Beta source ranges are constrained by the
proof and the candidate affine output range is checked at compilation; the
LN1 configuration is also checked against the following QKV input range. The
public LN2 output is range-checked by the verifier. These are configured
contracts, not bounds inferred from this sample.
D-MATH-CHECKPOINT.md records the conditional bounds and proof obligations.

On the same saved residual with the original LN1, the prior offline Q7/Q12/
Q16/Q19 reciprocal-fraction experiment measured mean absolute FP32 errors of
0.000737721 / 0.000329994 / 0.000327770 / 0.000327626 and maxima of
0.0217340 / 0.00225759 / 0.00225759 / 0.00225759. This is one sample and a
numeric reference only; it is not a proof-cost measurement. The unified D model
changes LN1 as well: its independent reference compared all 49,152 elements,
and its FP32 max / mean / P99 / P99.9 were 0.002257586 / 0.000327252 /
0.001122633 / 0.001425261. Same-input float LN2 comparison and separate
upstream error are retained in the raw numeric evidence; errors from different
references must not be subtracted as if they were additive.

The actual T16 and T512 buckets were built, committed and inferred at lengths
16 and 65 respectively. A separate T16 D model round trip also passed; no
complete T512 proof was executed. The per-row limb
bounds do not depend on token count, but shape, padding and PCS capacity still
require their respective bucket checks. B permits multiple solutions within its
stated constraints; see FUSED-CHECKPOINT.md. Under the documented Q24 tolerance
0.5, divisor lower bound, Q20 epsilon bound and authenticated Q12 gamma maximum
6189, that derivation gives a conservative output envelope below 0.024504
against exact real normalization of the same quantized input centered at the
floored mean. It is not an attained maximum or an FP32 equivalence bound;
mean, input and weight quantization remain separate. Its sample match is not a
bound on all admissible witnesses. C was not independently implemented after the
instruction to replace it with D.

## Checks and evidence

For D, the saved proof passed verification in a separate process. Explicit
negative checks covered omitted relation/input bridge/LN1/LN2/score, altered
root/merge/mask/EXP/input/output/padding and wrong request/length. The actual
formal entry was Gpt2Block. This test set does not establish all possible
invalid inputs or eliminate the need for review. The earlier feature-statistic
fixture produced the literal message `fixture shape`; the corresponding native
row fixture subsequently passed. Both original logs remain separately saved.

The final source passed `cargo test --workspace --locked --offline`: 108 reported suites, 318 passed, 0 failed, 53 explicitly ignored. Debug and Release workspace test targets compiled, and `cargo fmt --all -- --check` passed. Ignored tests were not counted as passes. The actual GPT-2 model, independent verification and negative controls listed above were invoked separately with their fixtures. The previously completed regression at 6bd18b1 is retained as an intermediate run and is not substituted for these final-source tests.

The original raw logs, proof, authenticated fixtures and recovery bundle are
retained in authorized evidence storage; their SHA256 values are in the
accompanying manifest. No private machine location or credentials are included
in the repository. Proofs and large fixtures are not embedded in this report.
